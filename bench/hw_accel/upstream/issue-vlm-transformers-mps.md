### Bug

The Transformers VLM engine does not accept MPS. In
`docling/models/inference_engines/vlm/transformers_engine.py`, `initialize()` calls `decide_device()` with
`supported_devices=[CPU, CUDA, XPU]`. This affects every inline VLM stage that has no MLX export, for example
the default formula enrichment (`codeformulav2`):

- With `AcceleratorOptions(device=AcceleratorDevice.MPS)`, the conversion fails with
  `AcceleratorDeviceNotAvailableError: MPS is not supported by this model. Supported devices: ['cpu', 'cuda', 'xpu']`.
  So on a Mac you cannot use MPS for layout and also enable `do_formula_enrichment`.
- With `AcceleratorDevice.AUTO` (the default) on Apple silicon, the engine silently runs on the CPU.

The older `InlineVlmOptions.supported_devices` default includes MPS, so this looks like a regression of the
pluggable VLM runtime (#2919).

When I add `AcceleratorDevice.MPS` to the list, CodeFormulaV2 runs on MPS without other changes.

Measurement: Mac mini, Apple M6, 40 research papers (338 pages, 454 formulas), Apple Vision OCR, TableFormer
accurate, 3 worker processes × 4 threads, model loading and one warm-up conversion excluded, median of 3 runs:

| Setting | Pages/s | Formula stage (busy s/page) |
| --- | --- | --- |
| CPU, `codeformulav2` (bfloat16, preset), first 5 papers | 0.081 | 26.15 |
| MPS, `codeformulav2` (bfloat16, preset), first 5 papers | 3.08 | 0.446 |
| MPS, `codeformulav2` (bfloat16, preset), all 40 papers | 1.59 | 1.32 |

Output: tables, figures, and all non-formula text are identical. In float32, the MPS and CPU formulas are
identical (26 of 26). In bfloat16 (the preset dtype), 3 of 26 formulas differ between MPS and CPU, but the CPU
in bfloat16 also differs from the CPU in float32. So the differences come from bfloat16, not from MPS.

### Steps to reproduce

```python
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

opts = PdfPipelineOptions(do_formula_enrichment=True)
opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.MPS)
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
converter.convert("tests/data/pdf/2206.01062.pdf")  # any PDF with a formula
```

On a Mac with Apple silicon, this raises `AcceleratorDeviceNotAvailableError`. With `AcceleratorDevice.AUTO`,
the formula model runs on the CPU (see the log line `Using device: cpu` of the Transformers engine).

### Docling version

```
Docling version: 2.159.0
Docling Core version: 2.109.0
Docling IBM Models version: 4.0.5
Docling Parse version: 7.28.0
```

The code is the same on `main` (bae625a4).

### Python version

Python 3.12.16, PyTorch 2.15.0, Transformers 5.22.2, macOS 27.2.1 (arm64).
