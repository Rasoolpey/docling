# Hardware acceleration study: Docling on Apple silicon vs NVIDIA

Working notes for a project in the `Rasoolpey/docling` fork. This file lives on the `hw-accel-bench` branch
and is **not** for the upstream pull request. Upstream code changes go on their own branch (see
"Upstream contribution").

**Status (2026-12-15):** Phase A done. The dev environment works, and the `mps-accurate` baseline from this
fork matches the pilot (section 3). Next: Phase B harness. The Linux box access details are still open.

---

## 1. Goal

Find the fastest way to run Docling PDF conversion, with output that matches the CPU result, on two machines:

| Machine | Compute units to test |
| --- | --- |
| **Mac mini, Apple M6, 34 GB RAM**, macOS | CPU, GPU (PyTorch MPS and/or Apple MLX), **Neural Engine** (Core ML) |
| **Linux box, NVIDIA GeForce RTX 3060** | CPU, GPU (CUDA) |

Then:

1. Decide which machine and settings parse the CircuitIntelliggence paper library (see section 2).
2. If Apple-silicon support needs Docling code changes (for example the formula model on the GPU), make them
   in this fork and propose them upstream as a pull request.

## 2. Why this matters (the decision it feeds)

The CircuitIntelliggence project (`~/Documents/CircuitIntelliggence`, GitHub `Rasoolpey/RAG-Altium-modelica-ansys`)
must parse ~5,000 research papers now and ~18,000 later (~8.5 pages per paper, ~150,000 pages) into a
searchable RAG library. **Its paper parsing is on hold until this comparison picks the parsing machine.** See
Phase 17.3 in that repo's `technical_rag_google_vm_todo.md`.

At the speeds measured so far:

| Setting (Mac mini M6) | Pages/s | Time for ~150,000 pages |
| --- | --- | --- |
| GPU, OCR on, no formula decoding | 2.0 | ~21 h |
| CPU, OCR on, formula decoding on | 0.06 | ~1 month |

Formula (equation) decoding is the main problem: it works well but only runs on the CPU in Docling today.

## 3. Baseline already measured (CircuitIntelliggence pilot, 2026-12-15)

Docling 2.159.0 from PyPI, PyTorch 2.15.0, Python 3.12, 3 worker processes × 4 threads, 40 papers / 338 pages,
0 failures in every run. Wall time excludes process start-up.

| Run name | Device | TableFormer | OCR | Formulas | Pages/s |
| --- | --- | --- | --- | --- | --- |
| `cpu-accurate` | CPU | accurate | off | off | 5.73 |
| `mps-accurate` | MPS | accurate | off | off | 9.90 |
| `mps-fast` | MPS | fast | off | off | 10.60 |
| `mps-accurate-ocr` | MPS | accurate | Apple Vision (`ocrmac`) | off | 2.03 |
| `cpu-ocr-formulas-5` | CPU | accurate | Apple Vision | on (5 papers, 28 pages) | 0.06 |

Findings:

- **OCR is required for papers.** With OCR off, 52 of 83 tables (in 16 of 29 papers) were caption-only,
  because publishers embed the table body as an image. With bitmap-region OCR on, 0 tables were empty. OCR
  reduced speed about 5× (9.9 → 2.0 pages/s). Small OCR errors: superscripts are lost (`mm²` → `mm'`).
- **TableFormer fast vs accurate:** 14 of 83 tables differ; fast is only ~7% faster. Keep accurate.
- **Formula decoding:** decoded 25 of 25 equations in 5 papers to good LaTeX (few glitches, e.g. a duplicated
  equation number), at ~6–7 minutes for a 4–11 page paper on the CPU.
- **Formula model refuses MPS:** `AcceleratorDeviceNotAvailableError: MPS is not supported by this model.
  Supported devices: ['cpu', 'cuda', 'xpu']`.
- The models download to `~/.cache/huggingface` (~511 MB at that point).

Unknown: which stage takes the time in the OCR run (layout, tables, or OCR). Measure this first (section 6).

**Check from this fork (2026-12-15):** commit `180f9de7` (`v2.159.0-4`), the dev environment of section 7,
the same runner and settings as `mps-accurate` (3 workers × 4 threads), 3 runs:

- Speed: 8.67, 10.36, 10.40 pages/s. The first run in a new environment is slow (cold caches), so always do
  a warm-up run. Median 10.36 pages/s, reference 9.90: a match.
- Output: runs 1–3 are identical (only the gzip header of `document.json.gz` changes). MPS output is
  deterministic run to run.
- Against the reference run (PyPI 2.159.0): 147 of 160 text files are identical, 13 are ≥ 99.9 % similar:
  one more `formula-not-decoded` region, figure crops 1 px smaller, one changed text run in a figure caption,
  table column padding. These come from the code version, not from the device.

## 4. Docling stages and where the device is chosen

Line numbers checked on this fork at `180f9de7` (`v2.159.0-4`) on 2026-12-15: all are correct. Check them
again after you merge a newer `upstream/main`.

| Stage | Model / engine | Device support today | Neural Engine route |
| --- | --- | --- | --- |
| Layout detection | object-detection model; engines in `docling/models/inference_engines/object_detection/` (`transformers_engine.py`, `onnxruntime_engine.py`) | PyTorch: CPU/CUDA/MPS. ONNX Runtime engine: providers come from options (`_resolve_providers`, ~l.139); its device check lists CPU and CUDA (~l.147) | ONNX Runtime `CoreMLExecutionProvider` (can target CPU+Neural Engine). Untested |
| Table structure | TableFormer (PyTorch) | CPU/CUDA/MPS (MPS works, measured above) | Convert to Core ML with `coremltools`. Untested, harder |
| OCR | `OcrMacOptions` (Apple Vision via `ocrmac`) on the Mac; on Linux e.g. EasyOCR (CUDA), RapidOCR, Tesseract | Apple Vision picks its own compute unit (likely the Neural Engine) | Already Apple's own framework |
| Formula decoding | CodeFormula VLM, `docling/models/stages/code_formula/code_formula_model.py` (~l.105) and VLM engine `docling/models/inference_engines/vlm/transformers_engine.py` (~l.197) | **Hard-coded `[CPU, CUDA, XPU]` in both places, no MPS** | Core ML conversion, or MLX on the GPU |

Useful facts:

- `docling/models/inference_engines/vlm/auto_inline_engine.py` already selects **MLX** (`mlx_vlm`) on
  macOS + MPS **if the model spec has an explicit MLX export** (`has_explicit_engine_export(VlmEngineType.MLX)`).
  CodeFormula has no MLX export, so it falls back to the Transformers engine, which rejects MPS.
- Upstream already did MLX work before: `.plans/completed/mlx-audio-asr.md`. Read it for the pattern they
  accepted.
- Per-stage timing: `docling.datamodel.settings.settings.debug.profile_pipeline_timings = True`
  (`docling/datamodel/settings.py`, l.63). The conversion result then carries timings per stage.

## 5. Test set and existing tools

- **Papers:** `~/Documents/CircuitIntelliggence/RAG Documents/pilot/papers/` (40 PDFs, 338 pages, 153 MB),
  sampled by year and size with seed 20261215. All have a text layer. Do **not** commit them anywhere
  (publishers' copyright). Copy them to the Linux box for its runs.
- **Reference outputs:** `~/Documents/CircuitIntelliggence/RAG Documents/pilot/out/<run name>/<paper>/` for
  the runs in section 3 (`document.md`, `sections.jsonl`, `tables.jsonl`, `figures.jsonl`, `meta.json`).
  Use `cpu-accurate` and `mps-accurate-ocr` as the CPU and OCR reference.
- **Runner:** `~/Documents/CircuitIntelliggence/knowledge/tools/kb03_parse_pilot.py`
  (`run --name --device cpu|mps --table accurate|fast --workers --threads --ocr --formulas --limit`, and
  `report`). It reuses `kb01_extract.convert_one`. For this project, write a new harness in
  `bench/hw_accel/` that adds per-stage timing and the CUDA / Core ML / MLX options; keep the same output
  layout so the outputs compare directly.

## 6. Method

1. **Same input, same work:** all 40 papers, same Docling commit, same options except the device under test.
2. **Warm-up excluded:** load the models and convert 1 paper before the timer starts. Report start-up time
   separately.
3. **Per-stage timing** with `profile_pipeline_timings`: layout, table structure, OCR, formula, plus total.
4. **Repeat 3 times;** report median pages/s and seconds per page for each stage.
5. **Also record:** peak RAM / VRAM, number of workers and threads, Docling commit, PyTorch / CUDA / macOS
   versions. Power draw if easy (`powermetrics` on the Mac, `nvidia-smi` on Linux).
6. **Output check against the CPU run:** a faster setting only counts if the output matches. Compare
   per paper: section text (character diff), table Markdown (cell-level diff), figure count, formula LaTeX.
   Report the number of differing tables / formulas, and read a sample of the differences.
7. Workers: find the best worker count per device (GPU and Neural Engine runs can be slower with many
   workers that share one accelerator).

## 7. Work plan

### Phase A: set up the fork

- [x] Fork `docling-project/docling` to `Rasoolpey/docling`; clone to `~/Documents/docling`
      (`origin` = fork, `upstream` = docling-project).
- [x] Branch `hw-accel-bench` for this README and the harness.
- [x] Set the git identity on this Mac (needed for signed-off commits, section 9).
- [x] Create the dev environment: `make setup` (or `uv sync`), then confirm the installed version and the line
      numbers in section 4. Result: `.venv` 2.4 GB, Python 3.12.16, `docling-slim` 2.159.0 (editable),
      `docling-ibm-models` 4.0.5, `docling-core` 2.109.0, PyTorch 2.15.0 (MPS available), Transformers
      5.22.2, ONNX Runtime 1.32.0 (providers: `CoreMLExecutionProvider`, `CPUExecutionProvider`), MLX 0.32.5,
      `mlx-vlm` 0.8.2, `ocrmac` 1.0.1. `coremltools` is not installed.
      **Note:** `make setup` installs only `docling-slim`. The pilot code calls
      `importlib.metadata.version("docling")` and fails. Fix:
      `uv pip install --no-deps ./packages/docling` (metadata only). `make setup` / `uv sync` removes it again.
- [x] Re-run one baseline setting from this fork to confirm it matches section 3 (`mps-accurate`, see the
      check at the end of section 3).

### Phase B: Mac mini M6

- [ ] Harness in `bench/hw_accel/` with per-stage timing and the output check.
- [ ] CPU and MPS per-stage profile, OCR on (find the slow stage).
- [ ] Formula model on MPS: allow `AcceleratorDevice.MPS` in the two lists in section 4 (local patch first);
      check output equality and speed. If MPS fails or is slow, try MLX (convert CodeFormula with `mlx-vlm`
      and register an MLX export).
- [ ] Neural Engine, layout: ONNX Runtime engine with `CoreMLExecutionProvider`
      (compute units `CPUAndNeuralEngine` vs `ALL`); needs `onnxruntime` with Core ML support and an ONNX
      export of the layout model.
- [ ] Neural Engine, tables / formulas: only if layout on the Neural Engine is clearly faster; Core ML
      conversion with `coremltools`.
- [ ] OCR alternatives on the Mac, if OCR is the slow stage (OCR only table regions, or a different engine).

### Phase C: Linux box with RTX 3060

- [ ] Get access: SSH host/IP and user name; OS version; NVIDIA driver and CUDA version (`nvidia-smi`); VRAM.
- [ ] Same environment (same Docling commit), copy the 40 papers.
- [ ] CPU, CUDA; OCR with a Linux engine (EasyOCR on CUDA, RapidOCR, or Tesseract); formulas on CUDA
      (supported natively).
- [ ] ONNX Runtime CUDA provider for layout, if useful.

### Phase D: compare and decide

- [ ] Results table (section 8): pages/s per stage and total, output differences, memory.
- [ ] Recommend the parsing machine and settings for the CircuitIntelliggence library, with and without
      formula decoding. Record the decision in that repo (Phase 17.3).

### Phase E: upstream contribution (only if the Mac work needs code changes)

- [ ] Open an issue upstream first that describes the problem and the proposed change (ask the owner before
      posting anything on GitHub).
- [ ] Implement on a new branch from `upstream/main` (not from `hw-accel-bench`), with tests and docs per
      `AGENTS.md`; run `make validate`.
- [ ] Open the pull request (ask the owner first).

## 8. Results

| Machine | Device / engine | OCR | Formulas | Layout s/p | Table s/p | OCR s/p | Formula s/p | Total pages/s | Differs from CPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mac M6 | — | — | — | — | — | — | — | — | — |
| RTX 3060 | — | — | — | — | — | — | — | — | — |

## 9. Rules for this project

- **Upstream rules** (`AGENTS.md`, `CONTRIBUTING.md`): communicate in ASD-STE100 Simplified Technical English;
  typed public APIs, Python 3.10+; focused tests; `make validate` before finishing. A DCO check runs on pull
  requests (`.github/workflows/dco-advisor.yml`), so **sign off every commit: `git commit -s`**.
- **Git identity** (global, set 2026-12-15): `Rasoolpey <rasool.peykarporsan@gmail.com>`.
- **No public GitHub actions without asking the owner:** issues, pull requests, comments, pushes of new
  branches.
- **Disk space:** keep the Mac lean. Delete local benchmark outputs after the results are recorded here.
  Keep the 40-paper set until both machines are measured.
- **Do not commit** the papers or their parsed outputs.

## 10. Open questions

- Linux box access details (section 7, Phase C).
- On Linux there is no Apple Vision: which OCR engine gives similar table recovery?
- Does a Core ML (Neural Engine) conversion keep the output equal to the CPU result?
- Is it worth decoding formulas for the whole library, or only on demand for retrieved pages?
