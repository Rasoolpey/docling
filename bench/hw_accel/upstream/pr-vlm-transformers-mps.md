Allow MPS in the Transformers VLM engine.

`TransformersVlmEngine.initialize()` gave `decide_device()` the list `[CPU, CUDA, XPU]`. With
`device=MPS`, every inline VLM stage without an MLX export failed with `AcceleratorDeviceNotAvailableError`,
for example the default formula enrichment (`codeformulav2`). With `device=AUTO` on Apple silicon, these
stages ran on the CPU. This change adds `AcceleratorDevice.MPS` to the list. The older
`InlineVlmOptions.supported_devices` default already includes MPS.

The docs and the CLI skill reference said that the Transformers engine does not run on MPS. This change
updates these two lines.

**Issue resolved by this Pull Request:**
Resolves #ISSUE

**Checklist:**

- [x] Documentation has been updated, if necessary.
- [ ] Examples have been added, if necessary. (Not necessary.)
- [x] Tests have been added, if necessary.

**Review evidence:**

- Before: with `device=MPS`, the engine raised `AcceleratorDeviceNotAvailableError`. With `device=AUTO` on
  a machine with MPS and no CUDA, it selected `cpu`.
- After: the engine selects `mps` in both cases.
- New test `tests/test_transformers_vlm_engine_device.py` reports MPS as the only accelerator and checks the
  device for `MPS` and `AUTO`. It fails without the change (2 failed: `'cpu' == 'mps'` and the
  `AcceleratorDeviceNotAvailableError`) and passes with it. It does not need MPS hardware.
- Measurement on a Mac mini (Apple M6), PDF pipeline with formula enrichment (`codeformulav2`, preset
  bfloat16), Apple Vision OCR, 3 worker processes, model loading excluded:
  - 5 papers (28 pages, 26 formulas): CPU 0.081 pages/s, MPS 3.08 pages/s. Formula stage 26.15 → 0.446
    busy s/page.
  - 40 papers (338 pages, 454 formulas): MPS 1.59 pages/s, 0 failures.
  - Output: tables, figures and all non-formula text identical to the CPU. In float32, the formulas are
    identical on MPS and CPU (26 of 26). In bfloat16, 3 of 26 differ, but the CPU in bfloat16 also differs
    from the CPU in float32. So the differences come from bfloat16, not from MPS.
- Checks: VALIDATE_RESULT
