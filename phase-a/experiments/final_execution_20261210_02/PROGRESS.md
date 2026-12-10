# Final execution progress — 2026-12-10

## Completed

- Corrected experiment `_02` is the only valid A/B/C run. The `_01` attempt used broader BIDSleep cache participants, was stopped before any test read, and is marked invalid; do not resume it.
- A/B/C training completed for eight epochs with checkpoints and best-validation outputs. Validation selected `B_slip`, epoch 8.
- Held-out FP32 test evaluated once after selection. Full report: `phase-a/artifacts/final_execution_report.md`; raw metrics in `selected_test_evaluation.json`.
- Full INT8 PTQ was converted twice with training-only calibration; balanced calibration uses 512 windows balanced across train participants and BIDSleep's approved train-only six. Corrected export and header: `model_int8.tflite`, `model_int8.h`; SHA-256 recorded in `quantization_report.json`.
- Same-window FP32/INT8 evaluation completed. Regression is large for UCI/PAMAP2 and HR; keep current INT8 artifact experimental and do not treat it as performance-equivalent.
- Ten held-out test vectors and quantized expected outputs generated in `virtual-watch/firmware_final/generated/`.
- Student 2 DSP-candidate router implemented and tests cover retention, deferral, retry, queue saturation, timestamps, sample identity, and 16-byte latent preservation. No event detector was trained.
- Full test suite: 60 passed, 3 skipped. New pipeline tests: 2 passed.
- BIDSleep adapter source and integration test now use `D:/Datasets/BIDSleep_subset_10` and the approved subset manifest.

## Remaining blockers

- Post-training INT8 has unacceptable task regression. QAT has not been run; `tensorflow_model_optimization` is absent and no TensorFlow/package install was attempted. Existing Phase A models remain unchanged.
- `virtual-watch/firmware_final` is source-prepared but has no ELF/HEX. `docker compose ... firmware-final-build` cannot connect because Docker Desktop's engine pipe `//./pipe/dockerDesktopLinuxEngine` is unavailable. No TFLM arena, flash/RAM, stack, or Renode timing measurement exists.
- Physical MCU latency and energy remain unmeasured.

## Resume

```powershell
$env:TQDM_DISABLE='1'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
& 'D:/venvs/wearable-tests/Scripts/python.exe' -m pytest -q
# After Docker Desktop's existing engine is available:
docker compose -f virtual-watch/docker-compose.yml run --rm firmware-final-build
docker compose -f virtual-watch/docker-compose.yml run --rm renode-final-test
```
