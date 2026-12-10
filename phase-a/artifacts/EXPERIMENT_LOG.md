# Wearable Research Experiment Log

## Phase 2.1–4 continuation (2026-12-09)

- Phase 2.1: audited task labels, split isolation, and existing metrics; no confirmed defect. No tuning or cache regeneration.
- Selected existing student checkpoint SHA-256 `dcfbfdfae78a6be9dac73d446411c770d4bbb67096765a8ba294d7242266a084`; preserved the source checkpoint.
- Phase 3: bounded QAT weight updates used 20,000 training windows for one epoch; validation data was checkpoint-selection-only. Calibration used 512 representative train windows across five datasets. Final TFLite candidate is 90,584 B; 57,214 deployed parameters; 2,449,152 MACs/window; strict INT8 I/O and zero float operators.
- Held-out evaluation used unchanged participant test splits and identical windows for FP32/INT8. Accuracy, macro F1, per-class precision/recall, confusion matrices and HR errors are in `slip_multitask_quantization_evaluation.json`.
- Phase 4: separate Zephyr 4.5.0/TFLM app built for `nrf52840dk/nrf52840`; Renode executed 26 held-out test vectors. 25/26 task predictions/HR tolerance checks agreed; vector 3 UCI HAR differs on a one-LSB near-tie. See `slip_multitask_firmware_validation.md`.
- Link footprint: 391,008 B Flash / 145,152 B RAM; tensor arena 35,840 B used / 131,072 B reserved; Renode main-stack peak 2,824 B. Timing is Renode simulation only; physical MCU measurements were not made.
- Regression checks and Robot run outcomes are recorded in `STATUS.md`; all original Phase A model and firmware artifacts remain unchanged.

## Superseded quantization candidate

An earlier post-conversion PTQ measurement used an invalid mask calibration path and showed an apparent large degradation. That candidate/result was discarded after the mask input was found to be double-scaled in the calibration helper. The final report is based on corrected raw binary-mask calibration and the bounded QAT candidate; the invalid measurements are not used as evidence.
