# Multitask INT8 Quantization and Evaluation

The deployed candidate is a full integer TFLite model exported from the QAT-adjusted multitask student. The source distilled checkpoint was left unchanged. The unused 640-dimensional teacher projection is pruned for deployment; the four deployed heads are UCI HAR activity, PAMAP2 activity, sleep stage and heart rate.

## Conversion

- TFLite size: **90,584 bytes**.
- Parameters: **139,774** in the trained source network; **57,214** retained in the deployed graph.
- MACs: **2,449,152 per window**.
- Inputs: two INT8 tensors, each `[1, 10, 256]`. Validity mask scale/zero point: `0.0039215689 / -128`; signal: `0.17751226 / -31`.
- Outputs: INT8 `[1,18]` PAMAP2 (`0.19537961 / 0`), `[1,1]` HR (`1.06986845 / 0`), `[1,6]` UCI HAR (`0.16848809 / -1`) and `[1,5]` sleep (`0.09721462 / 0`).
- All 19 operator types are in the pinned TFLM builtin resolver; the converted graph contains **zero float operators**. Exact operator/tensor metadata is in [`slip_multitask_quantization_report.json`](slip_multitask_quantization_report.json).
- Calibration used **512 windows from training participants only**, spanning all five datasets. QAT weight updates used **20,000 training windows** only; validation data was used only to select the QAT checkpoint, and test participants were excluded from both calibration and updates.
- The bounded QAT correction ran one epoch, batch size 128 (1,563 steps; 143.9 s), with checkpoint selection by validation loss. This does not claim a new teacher-distillation run.
- TFLite uses `x * sigmoid(1.702*x)` in place of unsupported GELU. Its scalar maximum absolute approximation error on `[-10, 10]` was `0.02034`. Keras/Torch FP32 reference output parity before quantization was within the report's recorded tolerance.

## Locked held-out test results

FP32 and INT8 were evaluated on the same participant-isolated test windows. Confusion matrices and per-class precision/recall are in [`slip_multitask_quantization_evaluation.json`](slip_multitask_quantization_evaluation.json).

| Task | Test windows | FP32 metric | INT8 metric | FP32/INT8 agreement |
|---|---:|---:|---:|---:|
| UCI HAR, accuracy / macro F1 | 2,075 | 0.5147 / 0.4901 | 0.5181 / 0.4965 | 0.9590 |
| PAMAP2, accuracy / macro F1 | 5,300 | 0.1891 / 0.1021 | 0.1949 / 0.1035 | 0.9128 |
| BIDSleep, accuracy / macro F1 | 45,076 | 0.3778 / 0.1547 | 0.3779 / 0.1583 | 0.9832 |
| PPG-DaLiA HR, MAE / RMSE (bpm) | 11,797 | 9.5211 / 14.0980 | 9.5032 / 13.9790 | 0.5083 within 1 bpm |

INT8 did not degrade aggregate accuracy/F1 or HR error on these held-out windows. That does not establish good absolute task quality: PAMAP2 and sleep scores remain modest. HR quantization error against the FP32 head had **1.60 bpm MAE** and **21.36 bpm maximum absolute error**; the large maximum remains a tail error to inspect before deployment decisions.

## Test coverage

Automated tests load the saved TFLite model, check input/output tensor types, run held-out vectors, compare expected outputs, inspect header byte identity, calibration provenance and evaluation metadata. Renode firmware parity and resource results are reported separately in [`slip_multitask_firmware_validation.md`](slip_multitask_firmware_validation.md).
