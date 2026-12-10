# Final wearable intelligence execution report

## Scope and data controls

Experiment directory: `phase-a/experiments/final_execution_20261210_02/`. The preceding `_01` run accidentally used full-cache BIDSleep training participants; it was stopped before test access, marked invalid, and preserved. Only `_02` results below are valid. BIDSleep training, validation, and test use the approved subset's 6/2/2 participant split. Other participant manifests and existing caches were not regenerated. Test windows were opened only after validation selected Student 1 B.

## Student 1 controlled training

All A/B/C variants used the same mask-aware temporal CNN, eight epochs, task-balanced training steps, train-only normalization, participant-isolated splits, and the same valid cached targets. All-invalid windows were excluded from supervised losses. The BIDSleep six-participant training subset contained 407 all-invalid windows; these were masked out. WESAD had no valid HR labels. UCI specialist soft targets were ID/label/participant aligned.

| Variant | Validation score | UCI HAR val acc / macro-F1 | PAMAP2 val acc / macro-F1 | Sleep val acc / macro-F1 | PPG-DaLiA HR val MAE / RMSE |
|---|---:|---:|---:|---:|---:|
| A supervised | 0.3537 | .7019 / .6417 | .1221 / .0295 | .3652 / .1070 | 13.36 / 16.60 bpm |
| B SLIP KD | **0.4050** | **.8019 / .7946** | **.2092 / .0694** | .3651 / .1070 | **12.66 / 15.96 bpm** |
| C SLIP + UCI CNN | 0.3942 | .7890 / .7794 | .1884 / .0468 | .3652 / .1070 | 12.94 / 16.24 bpm |

Selected B on the predeclared validation score. Held-out test: UCI HAR 2,075 windows, .5735 accuracy/.5834 macro-F1; PAMAP2 5,300, .2040/.0795; BIDSleep 10,188, .3634/.1066; PPG-DaLiA HR 11,797, 16.69 MAE/21.97 RMSE bpm. Compared on identical test IDs with the previous distilled checkpoint, B improves UCI accuracy/F1 and PAMAP2 accuracy, but not PAMAP2 F1, sleep F1, or HR error. The older checkpoint was trained with the larger BIDSleep partition, so this is not a matched training-data-budget comparison.

## INT8 conversion and regression

Selected B only. Full integer TFLite, 512 calibration windows from train splits only, balanced over UCI 19, PAMAP2 6, BIDSleep subset 6, PPG-DaLiA 10, and WESAD 10 training participants. BIDSleep calibration included only its six train participants. Model file: 120,512 bytes; SHA-256 `6fa14644473e91cf3d1335e1e5e60f7f5f1cfe9448be048d984b6fd3492f63d3`. C header is generated and hash-checked. 107,340 source parameters including training heads; 64,440 deployed parameters excluding projection/statistics heads; 7,167,488 MACs/window. Largest single layer output is 32,768 bytes; cumulative hook bound is 648,160 bytes and is not a TFLM arena measure.

Both inputs and all six outputs are INT8. Inputs: `signal` [1,10,256], scale .00392156886, zero -128; `valid` [1,10,256], scale .09044117481, zero 14. Outputs by width: UCI 6 (.11386696, 72), PAMAP2 18 (.29221678, 94), sleep 5 (.02287993, 101), HR 1 (.36015847, -128), latent 16 (.18130741, 2), quality 10 (.00648370, -93). FlatBuffer builtins: ADD, BATCH_TO_SPACE_ND, CONCATENATION, CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, MEAN, MUL, PACK, PAD, RESHAPE, RSQRT, SHAPE, SPACE_TO_BATCH_ND, SQUARED_DIFFERENCE, STRIDED_SLICE, SUB, TRANSPOSE. No float operators were reported.

PTQ regression is material and blocks deployment readiness. On identical held-out windows, INT8 UCI accuracy/F1 is .2593/.1424 (FP32 .5735/.5834; prediction agreement .454); PAMAP2 .0940/.0142 (FP32 .2040/.0795; agreement .210); sleep .3633/.1069 (FP32 .3634/.1066; agreement .999); HR MAE/RMSE 18.57/23.79 bpm (FP32 16.69/21.97; within-1-bpm agreement .091). A first narrow participant sampler was retained as an audit artifact; participant-balanced recalibration did not fix the degradation. QAT remains required before considering this INT8 model for deployment. `tensorflow_model_optimization` is absent; no package or TensorFlow installation was attempted.

## Student 2 and embedded validation

Student 2 remains a transparent DSP-candidate routing policy; there are no validated event labels and no learned event detector. The rule router unit tests cover no-candidate retention, quality/confidence deferral, retries, queue capacity, timestamps, sample IDs, and 16-byte latent preservation. Historical 50-second simulation baseline remains continuous 50 wakeups/449.2 KB versus DSP 1 wakeup/24.3 KB; this is traffic simulation, not event accuracy or energy measurement.

An isolated Zephyr `firmware_final` app, exact TFLite header, ten held-out vectors (six UCI classes plus PAMAP2, sleep, HR, and a low-validity-mask input), quantization checks, operator registration, UART checks, arena allocation and Renode recipe are prepared. Build/Renode are **not verified**: Docker Desktop was launched but the Docker engine pipe remained unavailable. The app reserves 96 KiB for the arena; actual arena use, ELF/HEX, flash, SRAM, stack and Renode timing remain unmeasured. No MCU execution or physical timing/energy claim is made.

## Tests

Full repository suite after updating the BIDSleep source path and documentation contract: **60 passed, 3 skipped, 5 warnings**. New DSP routing/export contract tests: **2 passed** (included in the full suite). The earlier run before these fixes was 58 passed, 3 skipped, 2 failed; both failures were corrected. Firmware/Renode tests were not run because Docker Desktop's engine pipe remained unavailable.

Detailed machine-readable reports, per-class metrics, confusion matrices, agreement and errors are saved beside the checkpoints and exports in the experiment directory.
