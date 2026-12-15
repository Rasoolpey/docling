"""Hardware acceleration benchmark for Docling PDF conversion (see README.md in this folder).

Commands:

    python bench/hw_accel/bench.py run --name mps-ocr --device mps --ocr mac [--formulas] [--workers 3]
        [--threads 4] [--repeat 3] [--limit N] [--table accurate|fast] [--papers DIR] [--out DIR]
    python bench/hw_accel/bench.py report [--out DIR]
    python bench/hw_accel/bench.py compare REF RUN [--show 3]

Method (README section 6):
  - Each worker process builds the converter and converts one warm-up paper. A barrier then starts the timer,
    so model loading and the first (cold) conversion are not in the timed wall time. Start-up is recorded.
  - The whole paper set is converted --repeat times in the same warm pool. `report` shows the median.
  - Per-stage busy time comes from Docling's `profile_pipeline_timings`. The standard PDF pipeline runs its
    stages in parallel threads and the workers run in parallel, so the stage times are busy time summed over
    all workers. They do not add up to the wall time.

Output layout per paper (same as the CircuitIntelliggence pilot, so `compare` works on both):
  <out>/<run>/<paper[:80]>/document.md, sections.jsonl, tables.jsonl, figures.jsonl, meta.json
Figure images are not saved (only their size), so the timed work is Docling itself.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "out"
DEFAULT_PAPERS = Path(
    os.environ.get(
        "HW_BENCH_PAPERS",
        Path.home() / "Documents" / "CircuitIntelliggence" / "RAG Documents" / "pilot" / "papers",
    )
)
IMAGES_SCALE = 2.0  # same as the pilot
STAGES = ("page_parse", "layout", "table_structure", "ocr", "doc_enrich", "page_assemble",
          "reading_order", "doc_assemble", "pipeline_total")

_converter: Any = None
_cfg: dict[str, Any] = {}


# ---------------------------------------------------------------- worker side


def _build_converter(cfg: dict[str, Any]) -> Any:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        OcrMacOptions,
        PdfPipelineOptions,
        RapidOcrOptions,
        TableFormerMode,
        TesseractOcrOptions,
    )
    from docling.datamodel.settings import settings
    from docling.document_converter import DocumentConverter, PdfFormatOption

    settings.debug.profile_pipeline_timings = True
    opts = PdfPipelineOptions()
    device = {"cpu": AcceleratorDevice.CPU, "mps": AcceleratorDevice.MPS, "cuda": AcceleratorDevice.CUDA}
    opts.accelerator_options = AcceleratorOptions(num_threads=cfg["threads"], device=device[cfg["device"]])
    opts.do_ocr = cfg["ocr"] != "none"
    if opts.do_ocr:
        ocr_options = {"mac": OcrMacOptions, "easyocr": EasyOcrOptions, "rapidocr": RapidOcrOptions,
                       "tesseract": TesseractOcrOptions}
        opts.ocr_options = ocr_options[cfg["ocr"]]()
    opts.do_table_structure = True
    opts.table_structure_options.mode = {"accurate": TableFormerMode.ACCURATE, "fast": TableFormerMode.FAST}[
        cfg["table"]
    ]
    opts.generate_picture_images = True
    opts.images_scale = IMAGES_SCALE
    opts.document_timeout = cfg["timeout"]
    opts.do_formula_enrichment = cfg["formulas"]
    formula_model = cfg.get("formula_model", "codeformulav2")
    formula_dtype = cfg.get("formula_dtype", "preset")
    if cfg["formulas"] and formula_dtype != "preset":
        from docling.datamodel.pipeline_options import CodeFormulaVlmOptions
        from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions

        # Forces the Transformers engine (no MLX) with the given dtype; the preset uses bfloat16.
        opts.code_formula_options = CodeFormulaVlmOptions.from_preset(
            formula_model, engine_options=TransformersVlmEngineOptions(torch_dtype=formula_dtype)
        )
    elif cfg["formulas"] and formula_model != "codeformulav2":
        from docling.datamodel.pipeline_options import CodeFormulaVlmOptions

        # granite_docling has an MLX export: the auto engine selects MLX on macOS when the device is MPS.
        opts.code_formula_options = CodeFormulaVlmOptions.from_preset(formula_model)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _init_worker(cfg: dict[str, Any], barrier: Any) -> None:
    global _converter, _cfg
    import faulthandler
    import signal

    # `kill -USR1 <worker pid>` prints the Python stack of every thread to stderr (for stuck workers).
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg["threads"]))
    _cfg = cfg
    t0 = time.monotonic()
    _converter = _build_converter(cfg)
    kwargs = {"page_range": (1, cfg["warmup_pages"])} if cfg["warmup_pages"] else {}
    res = _converter.convert(cfg["warmup_pdf"], raises_on_error=False, **kwargs)
    errors = "; ".join(e.error_message for e in res.errors)[:300]
    print(f"[worker {os.getpid()}] warm-up {res.status.value} in {time.monotonic() - t0:.1f} s {errors}",
          file=sys.stderr, flush=True)
    barrier.wait()


def _pages_of(item: Any) -> list[int]:
    return sorted({p.page_no for p in (item.prov or [])})


def _sections(doc: Any) -> list[dict[str, Any]]:
    """Group the reading-order text into heading sections (same rules as the pilot's kb01_extract)."""
    from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TitleItem

    out: list[dict[str, Any]] = []
    path: list[str] = []
    cur: dict[str, Any] = {}
    has_title = False

    def start(heading: str, depth: int) -> None:
        nonlocal cur, path
        if cur and (cur["text"] or cur["tables"] or cur["figures"]):
            out.append(cur)
        path = (path[:depth] + [heading]) if heading else []
        cur = {"heading": heading or "(front matter)", "heading_path": list(path), "pages": set(),
               "text": [], "tables": [], "figures": []}

    start("", 0)
    t_ix = f_ix = 0
    for node, _lvl in doc.iterate_items():
        if isinstance(node, TitleItem):
            has_title = True
            start(node.text.strip(), 0)
        elif isinstance(node, SectionHeaderItem):
            lvl = max(int(node.level or 1), 1)
            start(node.text.strip(), lvl if has_title else lvl - 1)
        elif isinstance(node, TableItem):
            t_ix += 1
            cur["tables"].append(t_ix)
            cur["pages"].update(_pages_of(node))
            continue
        elif isinstance(node, PictureItem):
            f_ix += 1
            cur["figures"].append(f_ix)
            cur["pages"].update(_pages_of(node))
            continue
        else:
            text = getattr(node, "text", "") or ""  # not every node type has text
            if text.strip():
                cur["text"].append(text.strip())
        cur["pages"].update(_pages_of(node))
    if cur and (cur["text"] or cur["tables"] or cur["figures"]):
        out.append(cur)
    rows = []
    for i, s in enumerate(out, 1):
        pages = sorted(s["pages"])
        rows.append({"section_no": i, "heading": s["heading"], "heading_path": s["heading_path"],
                     "page_start": pages[0] if pages else None, "page_end": pages[-1] if pages else None,
                     "text": "\n\n".join(s["text"]), "tables": s["tables"], "figures": s["figures"]})
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _memory_mb() -> dict[str, float | None]:
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux
    accel = None
    if _cfg.get("device") == "mps":
        import torch

        accel = torch.mps.driver_allocated_memory() / 2**20
    elif _cfg.get("device") == "cuda":
        import torch

        accel = torch.cuda.max_memory_reserved() / 2**20
    return {"peak_rss_mb": round(rss_mb, 1), "accel_mb": None if accel is None else round(accel, 1)}


def convert_one(task: dict[str, Any]) -> dict[str, Any]:
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import DocItemLabel, ImageRefMode

    t0 = time.monotonic()
    d = Path(task["dir"])
    d.mkdir(parents=True, exist_ok=True)
    res_row: dict[str, Any] = {"item_id": task["item_id"], "pages": task["pages"], "error": None}
    try:
        res = _converter.convert(task["pdf"], raises_on_error=False)
        status = {ConversionStatus.SUCCESS: "success", ConversionStatus.PARTIAL_SUCCESS: "partial_success"}
        res_row["status"] = status.get(res.status, "failure")
        res_row["timings"] = {k: {"total": round(float(v.total()), 4), "count": v.count}
                              for k, v in res.timings.items()}
        doc = res.document
        if res_row["status"] == "failure" or doc is None:
            raise RuntimeError("; ".join(e.error_message for e in res.errors) or f"status {res.status}")
        tables = [{"table_no": i, "pages": _pages_of(t), "caption": t.caption_text(doc) or "",
                   "markdown": t.export_to_markdown(doc=doc)} for i, t in enumerate(doc.tables, 1)]
        figures = []
        for i, p in enumerate(doc.pictures, 1):
            row: dict[str, Any] = {"figure_no": i, "pages": _pages_of(p), "caption": p.caption_text(doc) or "",
                                   "image": None}
            img = p.get_image(doc)
            if img is not None:
                row["width_px"], row["height_px"] = img.size
            figures.append(row)
        n_formulas = sum(1 for t in doc.texts if t.label == DocItemLabel.FORMULA)
        sections = _sections(doc)
        doc.save_as_markdown(d / "document.md", image_mode=ImageRefMode.PLACEHOLDER)
        _write_jsonl(d / "sections.jsonl", sections)
        _write_jsonl(d / "tables.jsonl", tables)
        _write_jsonl(d / "figures.jsonl", figures)
        res_row.update(n_sections=len(sections), n_tables=len(tables), n_figures=len(figures),
                       n_formulas=n_formulas)
    except Exception as e:  # recorded, the run goes on
        res_row["status"] = "failure"
        res_row["error"] = f"{type(e).__name__}: {e}"
        res_row["traceback"] = traceback.format_exc()[-2000:]
    res_row["seconds"] = round(time.monotonic() - t0, 2)
    res_row.update(_memory_mb())
    res_row["pid"] = os.getpid()
    (d / "meta.json").write_text(json.dumps({**task, **res_row}, indent=1, ensure_ascii=False), encoding="utf-8")
    return res_row


# ---------------------------------------------------------------- main side


def _page_count(pdf: Path) -> int:
    import pypdfium2 as pdfium

    return len(pdfium.PdfDocument(str(pdf)))


def _environment(device: str) -> dict[str, Any]:
    import importlib.metadata as md

    import docling

    env: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                           "machine": platform.machine(), "cpu_count": os.cpu_count()}
    if sys.platform == "darwin":
        env["macos"] = platform.mac_ver()[0]
        env["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                     text=True, check=False).stdout.strip()
    for pkg in ("docling-slim", "docling-core", "docling-ibm-models", "docling-parse", "torch", "transformers",
                "onnxruntime", "mlx", "mlx-vlm", "ocrmac", "easyocr", "rapidocr"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    src = Path(docling.__file__).resolve().parents[1]
    git = subprocess.run(["git", "-C", str(src), "describe", "--tags", "--always", "--dirty"],
                         capture_output=True, text=True, check=False)
    env["docling_git"] = git.stdout.strip() or None
    if device == "cuda":
        import torch

        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def _tasks(papers: Path, out_dir: Path, limit: int | None) -> list[dict[str, Any]]:
    pdfs = sorted(papers.glob("*.pdf"))[: limit or None]
    return [{"item_id": f"paper:{p.stem}", "pdf": str(p), "pages": _page_count(p), "dir": str(out_dir / p.stem[:80])}
            for p in pdfs]


def cmd_run(a: argparse.Namespace) -> None:
    out_dir = a.out / a.name
    if (out_dir / "_run.json").exists() and not a.force:
        sys.exit(f"{out_dir} already has a run; use --force to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(a.papers, out_dir, a.limit)
    if not tasks:
        sys.exit(f"no PDFs in {a.papers}")
    pages = sum(t["pages"] for t in tasks)
    cfg = {"device": a.device, "table": a.table, "ocr": a.ocr, "formulas": a.formulas,
           "formula_model": a.formula_model, "formula_dtype": a.formula_dtype, "threads": a.threads,
           "timeout": a.timeout, "warmup_pdf": str(a.warmup or tasks[0]["pdf"]), "warmup_pages": a.warmup_pages}
    run: dict[str, Any] = {"name": a.name, **cfg, "workers": a.workers, "repeat": a.repeat, "papers": len(tasks),
                           "pages": pages, "environment": _environment(a.device),
                           "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repeats": []}
    print(f"[{a.name}] {len(tasks)} papers, {pages} pages; device={a.device} ocr={a.ocr} formulas={a.formulas} "
          f"table={a.table} workers={a.workers} threads={a.threads} repeat={a.repeat}", flush=True)
    ctx = get_context("spawn")
    barrier = ctx.Barrier(a.workers + 1)
    t_start = time.monotonic()
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(cfg, barrier)) as pool:
        barrier.wait(timeout=a.timeout)  # BrokenBarrierError if a worker cannot start
        run["startup_s"] = round(time.monotonic() - t_start, 1)
        print(f"[{a.name}] workers ready after {run['startup_s']} s (model load + warm-up)", flush=True)
        for r in range(1, a.repeat + 1):
            t0 = time.monotonic()
            results = []
            for res in pool.imap_unordered(convert_one, tasks):
                results.append(res)
                if a.verbose or res["status"] == "failure":
                    print(f"[{a.name} r{r}] {len(results)}/{len(tasks)} {res['status']:<15} {res['pages']:>3}p "
                          f"{res['seconds']:>7}s {res['item_id'][:60]} {res.get('error') or ''}", flush=True)
            wall = time.monotonic() - t0
            rep = {"repeat": r, "wall_s": round(wall, 2), "pages_per_s": round(pages / wall, 3),
                   "failures": sum(x["status"] == "failure" for x in results), "results": results}
            run["repeats"].append(rep)
            print(f"[{a.name} r{r}] {pages} pages in {wall:.1f} s = {pages / wall:.2f} pages/s, "
                  f"{rep['failures']} failures", flush=True)
            (out_dir / "_run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    _print_summary([_summary(run)])


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    pages = run["pages"]
    s: dict[str, Any] = {"name": run["name"], "device": run["device"], "ocr": run["ocr"],
                         "formulas": (run["formula_model"] + ("" if run.get("formula_dtype", "preset") == "preset"
                                                             else f"/{run['formula_dtype']}"))
                         if run["formulas"] and "formula_model" in run else run["formulas"],
                         "workers": run["workers"], "threads": run["threads"],
                         "pages": pages, "startup_s": run.get("startup_s"), "n_repeats": len(run["repeats"])}
    if not run["repeats"]:
        return s
    s["pages_per_s"] = statistics.median(r["pages_per_s"] for r in run["repeats"])
    s["pages_per_s_all"] = [r["pages_per_s"] for r in run["repeats"]]
    s["failures"] = max(r["failures"] for r in run["repeats"])
    for stage in STAGES:
        per_rep = [sum(x.get("timings", {}).get(stage, {}).get("total", 0.0) for x in r["results"]) / pages
                   for r in run["repeats"]]
        s[f"{stage}_s_per_page"] = statistics.median(per_rep)
    results = [x for r in run["repeats"] for x in r["results"]]
    s["peak_rss_mb"] = max((x.get("peak_rss_mb") or 0) for x in results)
    s["accel_mb"] = max((x.get("accel_mb") or 0) for x in results) or None
    return s


def _print_summary(rows: list[dict[str, Any]]) -> None:
    cols = ["name", "device", "ocr", "formulas", "workers", "pages_per_s", "pages_per_s_all", "startup_s"]
    cols += [f"{st}_s_per_page" for st in STAGES] + ["peak_rss_mb", "accel_mb", "failures"]
    short = {f"{st}_s_per_page": st.replace("pipeline_total", "total") + " s/p" for st in STAGES}
    print("| " + " | ".join(short.get(c, c) for c in cols) + " |")
    print("|" + " --- |" * len(cols))
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        print("| " + " | ".join(cells) + " |")


def cmd_report(a: argparse.Namespace) -> None:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(a.out.glob("*/_run.json"))]
    # Pilot runner folders (copied in for `compare`) have no "repeats": skip them.
    _print_summary([_summary(r) for r in runs if "repeats" in r])


# ---------------------------------------------------------------- output check

_FORMULA_RE = re.compile(r"^\$\$\n?(.*?)\n?\$\$$", re.S | re.M)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _table_cells(markdown: str) -> list[list[str]]:
    rows = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.fullmatch(r"\|[\s\-:|]*\|", line):
            continue
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def _formulas(md: str) -> list[str]:
    return [m.strip() for m in _FORMULA_RE.findall(md)]


def _changed_chars(a: str, b: str) -> int:
    """Changed characters: a line diff first, then a character diff inside each changed block (fast)."""
    la, lb = a.splitlines(keepends=True), b.splitlines(keepends=True)
    changed = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, la, lb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        xa, xb = "".join(la[i1:i2]), "".join(lb[j1:j2])
        if op == "replace" and len(xa) + len(xb) < 20000:
            sm = difflib.SequenceMatcher(None, xa, xb, autojunk=False)
            changed += sum(max(k2 - k1, m2 - m1) for o, k1, k2, m1, m2 in sm.get_opcodes() if o != "equal")
        else:
            changed += max(len(xa), len(xb))
    return changed


def _resolve_run(name: str, out: Path) -> Path:
    p = out / name
    return p if p.is_dir() else Path(name).expanduser()


def cmd_compare(a: argparse.Namespace) -> None:
    ref, run = _resolve_run(a.ref, a.out), _resolve_run(a.run, a.out)
    totals = {"papers": 0, "papers_text_differs": 0, "text_chars_ref": 0, "text_chars_changed": 0,
              "tables_ref": 0, "tables_run": 0, "empty_tables_ref": 0, "empty_tables_run": 0, "tables_differ": 0, "cells_ref": 0, "cells_differ": 0,
              "figures_ref": 0, "figures_run": 0, "papers_figure_count_differs": 0, "formulas_ref": 0,
              "formulas_run": 0, "formulas_differ": 0, "formula_placeholders_ref": 0, "formula_placeholders_run": 0,
              "papers_missing": 0}
    samples: list[str] = []
    for pdir in sorted(x for x in ref.iterdir() if x.is_dir()):
        rdir = run / pdir.name
        if not (rdir / "document.md").is_file() or not (pdir / "document.md").is_file():
            totals["papers_missing"] += 1
            continue
        totals["papers"] += 1
        # Section text, joined per paper; character-level difference.
        ta = "\n".join(s["text"] for s in _read_jsonl(pdir / "sections.jsonl"))
        tb = "\n".join(s["text"] for s in _read_jsonl(rdir / "sections.jsonl"))
        totals["text_chars_ref"] += len(ta)
        if ta != tb:
            totals["papers_text_differs"] += 1
            totals["text_chars_changed"] += _changed_chars(ta, tb)
            if len(samples) < a.show:
                diff = difflib.unified_diff(ta.splitlines(), tb.splitlines(), lineterm="", n=0)
                samples.append(f"## text {pdir.name[:60]}\n" + "\n".join(list(diff)[2:8]))
        # Tables, matched by number; cell-level difference (padding ignored).
        tab_a, tab_b = _read_jsonl(pdir / "tables.jsonl"), _read_jsonl(rdir / "tables.jsonl")
        totals["tables_ref"] += len(tab_a)
        totals["tables_run"] += len(tab_b)
        # Caption-only tables (no cell rows): the table body was an image and OCR did not recover it.
        totals["empty_tables_ref"] += sum(not _table_cells(t["markdown"]) for t in tab_a)
        totals["empty_tables_run"] += sum(not _table_cells(t["markdown"]) for t in tab_b)
        for i, t in enumerate(tab_a):
            ca = _table_cells(t["markdown"])
            totals["cells_ref"] += sum(len(r) for r in ca)
            cb = _table_cells(tab_b[i]["markdown"]) if i < len(tab_b) else []
            if ca == cb:
                continue
            totals["tables_differ"] += 1
            flat_a = [c for r in ca for c in r]
            flat_b = [c for r in cb for c in r]
            if len(ca) == len(cb) and all(len(x) == len(y) for x, y in zip(ca, cb)):
                totals["cells_differ"] += sum(x != y for x, y in zip(flat_a, flat_b))
            else:  # shape changed: count every cell of the larger table
                totals["cells_differ"] += max(len(flat_a), len(flat_b))
            if len(samples) < a.show:
                diff = difflib.unified_diff(t["markdown"].splitlines(),
                                            (tab_b[i]["markdown"] if i < len(tab_b) else "").splitlines(),
                                            lineterm="", n=0)
                samples.append(f"## table {i + 1} {pdir.name[:60]}\n" + "\n".join(list(diff)[2:8]))
        # Figures: count only.
        fa, fb = len(_read_jsonl(pdir / "figures.jsonl")), len(_read_jsonl(rdir / "figures.jsonl"))
        totals["figures_ref"] += fa
        totals["figures_run"] += fb
        totals["papers_figure_count_differs"] += fa != fb
        # Formulas: decoded LaTeX blocks and not-decoded placeholders in document.md.
        ma, mb = (pdir / "document.md").read_text(encoding="utf-8"), (rdir / "document.md").read_text(encoding="utf-8")
        la, lb = _formulas(ma), _formulas(mb)
        totals["formulas_ref"] += len(la)
        totals["formulas_run"] += len(lb)
        totals["formulas_differ"] += sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
        totals["formula_placeholders_ref"] += ma.count("<!-- formula-not-decoded -->")
        totals["formula_placeholders_run"] += mb.count("<!-- formula-not-decoded -->")
    print(f"compare {ref} -> {run}")
    for k, v in totals.items():
        print(f"  {k}: {v}")
    if totals["text_chars_ref"]:
        print(f"  text_changed_pct: {100 * totals['text_chars_changed'] / totals['text_chars_ref']:.3f}")
    for s in samples:
        print(s)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for run outputs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    r.add_argument("--table", choices=("accurate", "fast"), default="accurate")
    r.add_argument("--ocr", choices=("none", "mac", "easyocr", "rapidocr", "tesseract"), default="none")
    r.add_argument("--formulas", action="store_true", help="formula enrichment (equations to LaTeX)")
    r.add_argument("--formula-model", choices=("codeformulav2", "granite_docling"), default="codeformulav2",
                   help="formula preset (granite_docling runs on MLX on Apple silicon with --device mps)")
    r.add_argument("--formula-dtype", choices=("preset", "float32", "float16", "bfloat16"), default="preset",
                   help="formula model dtype; not 'preset' forces the Transformers engine")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--limit", type=int)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--papers", type=Path, default=DEFAULT_PAPERS)
    r.add_argument("--warmup", type=Path, help="warm-up PDF (default: the first paper)")
    r.add_argument("--warmup-pages", type=int, default=0, help="convert only the first N warm-up pages (0 = all)")
    r.add_argument("--force", action="store_true", help="replace an existing run with the same name")
    r.add_argument("--verbose", action="store_true", help="print one line per paper")
    sub.add_parser("report")
    c = sub.add_parser("compare", help="compare a run with a reference run (name in --out, or a path)")
    c.add_argument("ref")
    c.add_argument("run")
    c.add_argument("--show", type=int, default=3, help="number of sample differences to print")
    a = ap.parse_args(argv)
    {"run": cmd_run, "report": cmd_report, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
