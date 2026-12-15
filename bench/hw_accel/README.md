# Hardware acceleration study: Docling on Apple silicon vs NVIDIA

Working notes for a project in the `Rasoolpey/docling` fork. This file lives on the `hw-accel-bench` branch
and is **not** for the upstream pull request. Upstream code changes go on their own branch (see
"Upstream contribution").

**Status (2026-12-15):** Phase A done. Phase B partly done: the harness (`bench.py`) works, and the Mac
CPU and MPS profiles with OCR are in section 8. Formulas on MPS work with a one-line patch (38× faster than
CPU, section 8 "Formulas (Mac)"). **Next: the Linux box (Phase C). Start at "Linux handoff"
in section 7.** The Mac formula and Neural Engine tests (Phase B) continue after that.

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
| Formula decoding | `CodeFormulaVlmModel` (`docling/models/stages/code_formula/code_formula_vlm_model.py`), default preset `codeformulav2` (`docling-project/CodeFormulaV2`, bfloat16), run by the VLM engine `docling/models/inference_engines/vlm/transformers_engine.py` (~l.197) | **Hard-coded `[CPU, CUDA, XPU]` in `transformers_engine.py`, no MPS.** (The legacy `code_formula_model.py` ~l.105 has the same list, but the standard pipeline does not use it; only the model downloader does.) | Core ML conversion, or MLX on the GPU |

Useful facts:

- `docling/models/inference_engines/vlm/auto_inline_engine.py` already selects **MLX** (`mlx_vlm`) on
  macOS + MPS **if the model spec has an explicit MLX export** (`has_explicit_engine_export(VlmEngineType.MLX)`).
  `codeformulav2` has no MLX export, so it falls back to the Transformers engine, which rejects MPS.
- **A second formula preset exists: `granite_docling`** (`CodeFormulaVlmOptions.from_preset("granite_docling")`,
  `ibm-granite/granite-docling-258M`). It **has** an MLX export (`granite-docling-258M-mlx`), so on the Mac
  with `--device mps` it runs on MLX with no code change. The harness option is
  `--formulas --formula-model granite_docling`. Output quality against `codeformulav2` is not known yet.
- OCR engines and the device: EasyOCR uses the GPU when the device is CUDA or MPS. RapidOCR (ONNX Runtime
  backend) uses CUDA when the device is CUDA (needs `onnxruntime-gpu`, which the Linux extras install).
- Upstream already did MLX work before: `.plans/completed/mlx-audio-asr.md`. Read it for the pattern they
  accepted.
- Per-stage timing: `docling.datamodel.settings.settings.debug.profile_pipeline_timings = True`
  (`docling/datamodel/settings.py`, l.63). The conversion result then carries timings per stage.

## 5. Test set and existing tools

- **Papers:** `~/Documents/CircuitIntelliggence/RAG Documents/pilot/papers/` (40 PDFs, 338 pages, 153 MB),
  sampled by year and size with seed 20261215. All have a text layer. Do **not** commit them anywhere
  (publishers' copyright). Source: the owner's Google Drive library `KB01/KB03-literature/papers/` (same
  files, checked with `rclone check`). The file names are in `bench/hw_accel/papers.txt` (C3).
- **Reference outputs:** `~/Documents/CircuitIntelliggence/RAG Documents/pilot/out/<run name>/<paper>/` for
  the runs in section 3 (`document.md`, `sections.jsonl`, `tables.jsonl`, `figures.jsonl`, `meta.json`).
  Use `cpu-accurate` and `mps-accurate-ocr` as the CPU and OCR reference.
- **Pilot runner:** `~/Documents/CircuitIntelliggence/knowledge/tools/kb03_parse_pilot.py`. Not used any
  more; the harness below replaces it.
- **Harness: `bench/hw_accel/bench.py`** (this branch). Self-contained: it does not need the
  CircuitIntelliggence repo, so it also runs on Linux. Run it with the dev environment's Python:

  ```bash
  .venv/bin/python bench/hw_accel/bench.py run --name mps-ocr --device mps --ocr mac   # 3 repeats by default
  .venv/bin/python bench/hw_accel/bench.py report                                     # median table of all runs
  .venv/bin/python bench/hw_accel/bench.py compare cpu-ocr mps-ocr                     # output check
  ```

  - `run` options: `--device cpu|mps|cuda`, `--ocr none|mac|easyocr|rapidocr|tesseract`, `--formulas`,
    `--formula-model codeformulav2|granite_docling`, `--table accurate|fast`, `--workers 3`, `--threads 4`,
    `--repeat 3`, `--limit N`, `--papers DIR` (or env `HW_BENCH_PAPERS`), `--warmup-pages N`, `--verbose`.
  - Each worker loads the models and converts the first paper (warm-up). A barrier then starts the timer.
    The pool stays warm for all repeats.
  - Output: `bench/hw_accel/out/<run>/` (git-ignored). `_run.json` has the config, the environment versions,
    the start-up time, and per repeat the wall time and per paper the stage timings, peak RSS, and MPS/CUDA
    memory. Per paper: `document.md`, `sections.jsonl`, `tables.jsonl`, `figures.jsonl`, `meta.json`, the same
    layout as the pilot, so `compare` also accepts a pilot run folder as a path. Figure PNGs are not saved.
  - Stage times are **busy time summed over all workers** (the stages run in parallel threads, and the
    workers run in parallel). Compare them between runs; they do not add up to the wall time.
  - `compare REF RUN`: changed text characters, tables that differ and differing cells (padding ignored),
    caption-only ("empty") tables, figure count, decoded formulas (`$$` blocks) and
    `formula-not-decoded` placeholders. `--show N` prints sample differences.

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

- [x] Harness in `bench/hw_accel/` with per-stage timing and the output check (`bench.py`, section 5).
- [x] CPU and MPS per-stage profile, OCR on (find the slow stage). Results in section 8.
- [ ] **Apple Vision hang (found 2026-12-15):** in `cpu-ocr` repeat 2, one worker blocked forever inside
      Apple Vision text recognition (`VNRecognizeTextRequest` → `TextRecognition` → `semaphore_wait_trap`,
      0 % CPU) on `2024_Bai_Electric_Vehicle_Auxiliary_Power_Module_Using_GaN_HEMTs`. The same paper passed
      in 4 other runs, so the hang is intermittent. `document_timeout` cannot stop a blocked native call.
      The library run needs a per-paper watchdog that kills and replaces the worker. Find out how often it
      happens (for example 10 repeats with `--ocr mac`).
- [ ] Find why the pilot `mps-accurate-ocr` gave 2.03 pages/s and the harness `mps-ocr` gives 6.82, with
      the same output (12 of 2,490 table cells differ, from the newer code). Suspects: the pilot saved one
      quantized PNG per figure (~700 figures), or the pilot run was a cold first run. Test: harness with PNG
      saving, or the pilot runner on a warm system.
- [x] Formulas with `granite_docling` on MLX (`--device mps --formulas --formula-model granite_docling`):
      2.47 pages/s, but 23 of 26 formulas differ from `codeformulav2`. Results in section 8, "Formulas (Mac)".
- [x] Formula model on MPS: allow `AcceleratorDevice.MPS` in `transformers_engine.py` ~l.197 (local patch,
      reverted after the test, not committed). **It works:** 3.08 pages/s, 23 of 26 formulas identical to the
      CPU. Results in section 8, "Formulas (Mac)". This one-line change is the candidate for Phase E.
- [x] Formulas on MPS, the 3 differences: float32 makes MPS identical to the CPU; bfloat16 is the cause.
      All 40 papers with formulas on MPS: 1.59 pages/s (bfloat16), 0.84 (float32). Section 8.
- [ ] TableFormer on MPS: `table_structure_model.py` ~l.134 silently changes MPS to CPU ("Disable MPS here,
      until we know why it makes things slower", from 2024). So the "MPS" runs above ran TableFormer on the
      CPU. Upstream issue #3202 asks to remove this. Test with the fallback removed (local patch).
- [ ] Two harness notes: a warm-up can stop (one worker waited forever in its warm-up once, during a
      float32 run; not reproduced). Now each worker prints its warm-up result, and `kill -USR1 <pid>` prints
      its Python stacks to the log (faulthandler).
- [ ] EasyOCR on MPS (`--device mps --ocr easyocr`): the same OCR engine as on Linux, for a direct
      machine-to-machine comparison.
- [ ] Neural Engine, layout: ONNX Runtime engine with `CoreMLExecutionProvider`
      (compute units `CPUAndNeuralEngine` vs `ALL`); needs `onnxruntime` with Core ML support and an ONNX
      export of the layout model.
- [ ] Neural Engine, tables / formulas: only if layout on the Neural Engine is clearly faster; Core ML
      conversion with `coremltools`.
- [ ] OCR alternatives on the Mac, if OCR is the slow stage (OCR only table regions, or a different engine).

### Phase C: Linux box with RTX 3060 — **Linux handoff (do this next)**

The owner runs Claude Code on the Linux box itself. That session does not have the Mac's
`CLAUDE.local.md`, so the rules are in section 9 of this file. Read sections 5, 6, 8 and 9 first.
Run all commands from the repository root.

- [ ] **C0. Get the code.** The branch must be on GitHub first: on the Mac, push `hw-accel-bench` to `origin`
      (ask the owner). Then on Linux:

      ```bash
      git clone git@github.com:Rasoolpey/docling.git ~/docling && cd ~/docling
      git switch hw-accel-bench
      git remote add upstream git@github.com:docling-project/docling.git
      git config --global user.name Rasoolpey   # and user.email, see section 9
      ```

      The Docling code must be the same as on the Mac: `git describe --tags` must start with `v2.159.0-`, and
      `git diff 180f9de7 -- docling/` must be empty.
- [ ] **C1. Record the machine:** `cat /etc/os-release`, `uname -r`, `nproc`, `free -g`, `df -h ~`,
      `nvidia-smi` (driver, CUDA version, VRAM; the RTX 3060 has 12 GB, laptop models 6 GB). Write them in
      section 8.
- [ ] **C2. Dev environment.** Install `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then
      `make setup`. If `tesserocr` does not build, install the system libraries
      (`sudo apt install tesseract-ocr libtesseract-dev libleptonica-dev pkg-config`) and run it again.
      **Note:** on Linux x86_64 with Python 3.12, `uv.lock` resolves **PyTorch 2.13.0** (the Mac has 2.15.0).
      Record it. Then check the GPU:

      ```bash
      .venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
      .venv/bin/python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"   # expect CUDAExecutionProvider
      ```

      If `torch.cuda.is_available()` is `False`, compare the driver's CUDA version in `nvidia-smi` with
      `torch.version.cuda`; the driver must support that CUDA version.
- [ ] **C3. Test data, from the owner's Google Drive** (both items checked 2026-12-15):
      - **Papers:** the 40 pilot papers are in the paper library `KB01/KB03-literature/papers/`
        (Drive folder ID of `KB01`: `1itMrPFc1nl7GFRhcBoStW3Waeerr53Xc`, ~5,055 PDFs). Their file names are in
        `bench/hw_accel/papers.txt`. `rclone check` found 0 differences between the Mac copies and the Drive
        files. Download only these 40 files, not the whole folder.
      - **Mac reference outputs:** `My Drive/hw-accel-bench/hw_bench_refs.tar` (7.5 MB, sha256 starts
        `1561696d8fc1ea97`). It has `out/cpu-ocr`, `out/mps-ocr` (with `_run.json`, so `report` also shows the
        Mac rows) and the pilot formula reference `out/pilot-cpu-ocr-formulas-5`.

      With `rclone` and a Google Drive remote called `gdrive` (create it with `rclone config`):

      ```bash
      mkdir -p ~/hw_bench/papers
      rclone copy gdrive:KB03-literature/papers ~/hw_bench/papers \
          --drive-root-folder-id 1itMrPFc1nl7GFRhcBoStW3Waeerr53Xc --files-from bench/hw_accel/papers.txt
      rclone copy gdrive:hw-accel-bench/hw_bench_refs.tar ~/hw_bench/
      sha256sum ~/hw_bench/hw_bench_refs.tar | cut -c1-16   # 1561696d8fc1ea97
      mkdir -p bench/hw_accel/out && tar -xf ~/hw_bench/hw_bench_refs.tar -C bench/hw_accel
      export HW_BENCH_PAPERS=~/hw_bench/papers
      ls $HW_BENCH_PAPERS | wc -l   # 40
      ```

      Without `rclone`, download the same files in the browser (or another Drive client) to the same folders.
      Do not commit the papers or the outputs (`bench/hw_accel/out/` is git-ignored). Use only `rclone copy`,
      never `rclone sync`, on the Drive library.
- [ ] **C4. Smoke test:** `.venv/bin/python bench/hw_accel/bench.py run --name smoke --device cuda --ocr easyocr
      --limit 3 --repeat 1 --verbose`, then delete `bench/hw_accel/out/smoke`. The first run downloads the
      models (to `~/.cache/huggingface` and the EasyOCR / RapidOCR model folders).
- [ ] **C5. Timed runs** (all 40 papers, 3 repeats, 3 workers × 4 threads unless stated). In a second
      terminal, log the GPU: `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw
      --format=csv -l 1 > bench/hw_accel/out/<run>.gpu.csv`.

      | Run name | Options | Purpose |
      | --- | --- | --- |
      | `cpu-easyocr` | `--device cpu --ocr easyocr` | Linux CPU reference |
      | `cuda-easyocr` | `--device cuda --ocr easyocr` | main GPU result |
      | `cuda-rapidocr` | `--device cuda --ocr rapidocr` | second OCR engine (ONNX Runtime CUDA) |
      | `cuda-noocr` | `--device cuda` | layout + tables only |
      | `cuda-easyocr-w1`, `-w2`, `-w4`, `-w6` | best OCR run with `--workers 1/2/4/6` | best worker count; stop if VRAM is full |
      | `cuda-easyocr-formulas-5` | `--device cuda --ocr easyocr --formulas --limit 5` | formulas on CUDA (`codeformulav2`) |
      | `cuda-easyocr-granite-5` | same, plus `--formula-model granite_docling` | the formula model that runs on MLX on the Mac |

      Optional: `cpu-tesseract` (`--device cpu --ocr tesseract`), if EasyOCR and RapidOCR lose tables.
- [ ] **C6. Output checks** (`.venv/bin/python bench/hw_accel/bench.py compare REF RUN --show 5`):
      - `compare cpu-easyocr cuda-easyocr`: the GPU must give the same output as the CPU (on the Mac, MPS
        gave 0 differences).
      - `compare cpu-ocr cuda-easyocr` and `compare cpu-ocr cuda-rapidocr` (`cpu-ocr` = Mac, Apple Vision):
        OCR engine quality. **`empty_tables_run` must be 0 or near 0** (the Mac has 0 caption-only tables of
        83). Read the sample table differences: are they OCR errors or only different spacing?
      - `compare pilot-cpu-ocr-formulas-5 cuda-easyocr-formulas-5` and the same for `-granite-5`: formulas
        decoded, `formula-not-decoded` placeholders, and the LaTeX differences.
- [ ] **C7. Record** the `report` rows and the machine facts in section 8, the findings below it, and tick
      these boxes. Commit with `git commit -s` on `hw-accel-bench`. Push only after the owner says yes. Then
      continue on the Mac (`git pull`) or go to Phase D.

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

Harness `bench.py`, 40 papers / 338 pages, warm-up excluded, median of 3 repeats, TableFormer accurate.
Stage columns are busy seconds per page summed over all workers (section 5). Peak RSS is the largest worker.

| Machine | Run | Device | OCR | Formulas | Workers × threads | Pages/s (repeats) | Layout s/p | Table s/p | OCR s/p | Formula s/p | Peak RSS MB | GPU mem MB | Output vs CPU reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mac M6 | `cpu-ocr` | CPU | Apple Vision | off | 3 × 4 | **4.11** (4.11; repeat 2 hung, see Phase B) | 0.394 | 0.251 | 0.233 | — | 5,265 | — | reference |
| Mac M6 | `mps-ocr` | MPS | Apple Vision | off | 3 × 4 | **6.82** (7.16, 6.82, 6.64) | 0.131 | 0.152 | 0.227 | — | 4,344 | 2,325 | identical: 0 text chars, 0 of 83 tables, 0 of 703 figures |
| RTX 3060 | `cpu-easyocr` | CPU | EasyOCR | off | 3 × 4 | — | — | — | — | — | — | — | Linux reference |
| RTX 3060 | `cuda-easyocr` | CUDA | EasyOCR | off | 3 × 4 | — | — | — | — | — | — | — | — |
| RTX 3060 | `cuda-rapidocr` | CUDA | RapidOCR | off | 3 × 4 | — | — | — | — | — | — | — | — |

Mac M6 environment: macOS 27.2.1, Apple M6, 12 CPU cores, 34 GB, Python 3.12.16, PyTorch 2.15.0,
Docling code `180f9de7` (`v2.159.0-4`). Linux environment (recorded 2026-12-15): Ubuntu 26.04.1 LTS, kernel
7.0.0-48-generic, Intel Core i7-13700 (16 cores, 24 threads), 31 GB RAM, NVIDIA GeForce RTX 3060 12 GB (desktop
model), driver 580.196.07, driver CUDA 13.0. The desktop (GNOME remote desktop, browsers) uses ~1.9 GB VRAM
before any run, so ~10 GB is free for Docling. Free disk before setup: 7.7 GB of 468 GB. Clone at
`~/Documents/docling`, Docling code `v2.159.0-8-g68998237` (no diff to `180f9de7` in `docling/`).
Dev environment (`make setup`, `uv` 0.13.15): `.venv` 7.3 GB, **Python 3.14.4** (the system Python: the
repository has no `.python-version`, and this box has only 3.14 and 3.11), **PyTorch 2.15.0+cu132** (CUDA
runtime 13.2, `cuda.is_available()` True), Transformers 5.24.1, ONNX Runtime GPU 1.32.0 (providers:
`TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`), EasyOCR 1.7.2, RapidOCR 3.10.0,
`tesserocr` 2.13.0 (built with no extra system packages), `docling-ibm-models` 4.0.5, `docling-core` 2.109.0.
With Python 3.14, `uv.lock` resolves the same PyTorch as on the Mac (2.15.0); the PyTorch 2.13.0 of the C2 note
applies only to Python 3.12 on Linux. **Decision (owner, 2026-12-15): keep Python 3.14 on Linux.** The same
PyTorch on both machines matters more than the same Python, and the work runs in PyTorch and the OCR engines.

Linux setup notes (2026-12-15):

- Test data came from Drive with `rclone` 1.76.1 (installed to `~/.local/bin`, remote `gdrive`, scope
  `drive.readonly`). 40 of 40 papers, refs tar sha256 `1561696d8fc1ea97`: correct. The tar from the Mac adds
  `._*` AppleDouble files and `LIBARCHIVE.xattr` warnings on GNU tar: delete with `find bench/hw_accel/out -name '._*' -delete`.
- `bench.py report` failed on the pilot folder (`_run.json` from the pilot runner has no `repeats`). Fixed:
  `report` now skips such folders.
- **EasyOCR model download race:** on the first run, the 3 workers download the EasyOCR models at the same time
  into the same `~/.EasyOCR/model/temp.zip`, and 2 workers fail the warm-up (`FileNotFoundError`). Their models
  then load inside the timed part. Do one run with `--workers 1 --limit 1` first on a new machine.
- **EasyOCR is on the GPU, and it is slow:** test image 0.65 s on CUDA vs 4.3 s on CPU (6.6×). Smoke test
  (3 papers, 20 pages, 2 repeats, CUDA): 1.41 pages/s, OCR 1.75 s/p busy (Apple Vision on the Mac: 0.23 s/p).
- `cpu-easyocr` runs with `--repeat 1` (CPU EasyOCR takes ~1 h for the 40 papers). It is the output reference
  for `cuda-easyocr`; its speed is only indicative.

Findings (Mac, 2026-12-15):

- **MPS is 1.66× faster than CPU with OCR on, and the output is identical.** Layout is 3.0× faster on MPS
  (0.394 → 0.131 s/p), tables 1.65× faster (0.251 → 0.152 s/p). Apple Vision OCR has the same speed in both
  runs (~0.23 s/p), because it does not use the PyTorch device.
- **On MPS, OCR is now the largest stage** (0.227 of 0.420 busy s/p), then tables and layout. A faster OCR
  alone gives at most ~2× more speed.
- At 6.82 pages/s, 150,000 pages take ~6 h on the Mac (without formulas).
- Apple Vision OCR can hang (Phase B). The library run needs a watchdog.
- With OCR on, 0 of 83 tables are caption-only (without OCR: 52 of 83). This confirms the pilot.

### Formulas (Mac, 2026-12-15)

Harness, the first 5 papers (28 pages, 26 formulas; the same papers as the pilot `cpu-ocr-formulas-5`),
Apple Vision OCR, TableFormer accurate, 3 workers × 4 threads. MPS runs: median of 3 repeats. CPU run: 1
repeat (it takes 6 minutes). "Formula s/p" is the `doc_enrich` stage (busy time, summed over the workers).

| Run | Device | Formula model / engine | Pages/s (repeats) | Formula s/p | Formulas that differ from CPU (of 26) | Tables / text vs CPU |
| --- | --- | --- | --- | --- | --- | --- |
| `cpu-ocr-cf2-5` | CPU | `codeformulav2` / Transformers | 0.081 (0.081) | 26.15 | reference (identical to the pilot run: 0 of 26 differ) | reference |
| `mps-ocr-cf2-5` | MPS | `codeformulav2` / Transformers, **local patch** | **3.08** (3.08, 2.90, 3.12) | 0.446 | **3** | tables identical; 0.05 % text changed (formulas only) |
| `mps-ocr-granite-5` | MPS | `granite_docling` / **MLX**, no patch | 2.47 (2.45, 2.47, 2.47) | 0.603 | 23 | tables identical; 0.75 % text changed (formulas only) |
| `cpu-ocr-cf2-fp32-5` | CPU | `codeformulav2` / Transformers, **float32** (`--formula-dtype float32`) | 0.87 (0.87) | 2.13 | 1 (the table-text "formula") | tables identical |
| `mps-ocr-cf2-fp32-5` | MPS | `codeformulav2` / Transformers, **float32**, local patch | 1.84 (1.79, 1.84, 1.85) | 0.988 | 1; **identical to the CPU in float32** (0 of 26, 0 text changed) | tables identical |

**All 40 papers** (338 pages, 454 formulas), MPS, local patch, Apple Vision OCR:

| Run | Dtype | Pages/s (repeats) | Formula s/p | GPU mem MB / worker | Output |
| --- | --- | --- | --- | --- | --- |
| `mps-ocr` | (no formulas) | 6.82 (7.16, 6.82, 6.64) | — | 2,325 | reference for tables |
| `mps-ocr-cf2` | bfloat16 (preset) | **1.59** (1.61, 1.59, 1.58) | 1.319 | 3,034 | tables and figures identical to `mps-ocr`; **60 of 454 formulas differ from float32** |
| `mps-ocr-cf2-fp32` | float32 | 0.84 (0.84, 1 repeat) | 2.892 | 5,741 | = CPU float32 output (as on the 5 papers) |

Findings:

- **bfloat16 is the cause of all MPS-vs-CPU formula differences.** In float32, MPS and CPU give identical
  output. In bfloat16, the CPU also differs from float32 (1 of 26). So MPS is not less exact than the CPU;
  the dtype is the factor.
- **bfloat16 on the CPU is 10.7× slower than float32 on the CPU** (0.081 → 0.87 pages/s). The upstream
  preset sets `torch_dtype: bfloat16` for all devices, so a CPU-only user on this Mac decodes formulas 10×
  slower than necessary. Candidate for a second upstream change (use float32 on the CPU, or no bfloat16
  where the CPU has no fast bfloat16). Check the Linux CPU (i7-13700, no AVX-512) for the same effect.
- bfloat16 vs float32 on 40 papers: 60 of 454 formulas differ (1 only in whitespace). Median similarity of a
  differing pair 0.94; about a quarter are large differences, mostly where both outputs are already wrong
  (table text read as a formula, long repeated terms such as `+ \sigma_h + \sigma_h …`). Neither dtype is
  better in a consistent way.

- **`codeformulav2` on MPS is 59× faster than on the CPU in the formula stage (26.15 → 0.446 s/p), and 38×
  faster for the whole conversion (0.081 → 3.08 pages/s).** It needs only one change in Docling: add
  `AcceleratorDevice.MPS` to `supported_devices` in `docling/models/inference_engines/vlm/transformers_engine.py`
  (~l.197). Nothing else failed on MPS.
- MPS differences (3 of 26): 1 real error (`\frac{\pi}{2}` → `\frac{\hbar{\ell}}{2}`, paper
  `1997_Blaabjerg`), and 2 in "formulas" that are table text which layout labelled as formulas (wrong on the
  CPU too). Probable cause: the preset runs the model in bfloat16, and bfloat16 math on MPS and on the CPU is
  not bit-equal, so greedy decoding can take a different token. Tables, figures and all other text are
  identical.
- `granite_docling` on MLX: of the 26 formulas, 3 are identical, 8 are identical when the added equation
  number (`\quad (5)`) is removed, ~6 have only layout differences (`\boldsymbol`, `array`, spacing), 2 show
  bold vectors as `\pm b` (renders as "±b", wrong), and 3 include text from next to the formula. In a few
  cases Granite is more correct than CodeFormulaV2 (`1 + s\tau/\Delta` vs `1 + s/1/\Delta`). So the quality
  is similar, with different errors. It is slower than `codeformulav2` on MPS.
- **For the library on the Mac, with formulas (all 40 papers): 1.59 pages/s → 150,000 pages in ~26 h**
  (MPS, `codeformulav2`, bfloat16, patched); ~50 h in float32. The 5-paper sample (3.08 pages/s) was too
  optimistic: those papers have fewer formulas. Without the patch, the best Mac route is `granite_docling`
  on MLX (2.47 pages/s on the 5 papers; not measured on all 40).
- Start-up per worker: 11–13 s (`codeformulav2`), 23 s (`granite_docling`). GPU memory per worker ~3.0 GB
  (bfloat16), ~5.7 GB (float32).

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

- On Linux there is no Apple Vision: which OCR engine gives similar table recovery? (Phase C6.)
- How often does Apple Vision hang, and does it also hang with 1 worker? (Phase B.)
- Why is the harness 3.4× faster than the pilot runner for the same OCR output? (Phase B.)
- Does a Core ML (Neural Engine) conversion keep the output equal to the CPU result?
- Is it worth decoding formulas for the whole library, or only on demand for retrieved pages?
