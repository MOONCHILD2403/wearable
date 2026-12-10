# Wearable TinyML Project Status: Phase A & Virtual Watch Setup

## 1. Updated Roadmap & Milestones

| Step | Milestone | Status | Key Deliverables |
| :---: | :--- | :---: | :--- |
| **1** | **Sensor Schema & Validation** | **DONE** | Locked 9-modality YAML schema, timestamps, jitter, and 6 quality states (`phase-a/config/`, `phase-a/src/`). |
| **2** | **Dataset Adapters** | **DONE** | UCI HAR, PAMAP2, and WESAD adapters; subject-independent splitting; native rate preservation (`phase-a/preprocessing/`). |
| **3** | **Circular Buffer + DSP Event Engine** | **DONE** | 20s rolling buffer, 5s pre / 2s post context capture, 6 DSP triggers, cooldown merging, 4 transmission policies (`phase-a/buffering/`, `phase-a/triggers/`, `phase-a/engine/`). |
| **4** | **Tiny 1D CNN Activity Classifier** | **DONE** | FP32 UCI HAR six-class model, grouped participant splits, evaluation report, and resource accounting (`phase-a/student/`, `phase-a/artifacts/`). |
| **5** | **INT8 Quantization & Export** | **DONE** | Full integer INT8 TFLite model, C header byte array, train-only representative calibration, same-test-set comparison, tensor/operator report (`phase-a/student/`, `phase-a/artifacts/`). |
| **6** | **Zephyr + TFLM nRF52840 Integration** | **DONE** | Pinned Zephyr/TFLM/CMSIS-NN environment, firmware ELF/HEX, measured arena sizing, and Renode UART inference smoke test (`virtual-watch/`). |
| **7** | **Embedded Inference Validation & Profiling** | **DONE** | Held-out UCI HAR vectors, Python/TFLM output parity, Renode timer/stack profile, schema-derived memory accounting (`virtual-watch/testdata/`). |
| **8** | **Full Wearable Pipeline Integration** | **DONE** | Bounded multimodal ingestion, DSP event/context pipeline, CNN activity context, mock transport, Renode replay and memory validation. |

## Custom Teachers → FP32 Student 1 — 2026-12-10

- Four random-init custom specialist teachers and matched supervised A / custom-distilled B shared Student 1 runs completed in `phase-a/experiments/custom_teachers_student_20261210_01/`.
- Validation selected A supervised (score 0.5128, epoch 14) over B (0.5082, epoch 16). Selected FP32 checkpoint: `student1_selected_fp32.pt`, 59,953 parameters.
- Held-out test A macro-F1: UCI HAR 0.689, PAMAP2 0.247, BIDSleep 0.200, WESAD 0.402; PPG-DaLiA HR MAE/RMSE 12.13/16.42 bpm. B was stronger on UCI/PAMAP2/WESAD but weaker on sleep and HR. Full teacher/A/B/baseline metrics, confusion matrices, per-class metrics and exact sample-ID digests: `phase-a/experiments/custom_teachers_student_20261210_01/heldout_test_evaluation.json`.
- Distillation did not win validation selection. Shared-model negative transfer remains, especially HR and PAMAP2. WESAD results are dataset-defined affect classes, not clinical event results.
- Reproducible inference: `phase-a/experiments/custom_teachers_student_20261210_01/infer_student1.py`. Report: `phase-a/artifacts/custom_teachers_student1_fp32_report.md`.
- No Student 2, quantization/QAT, TFLite, firmware or Renode work was performed in this phase.

---

## 2. Step 3 Implementation Highlights (`phase-a/`)

### 3.1 Circular Buffer (`phase-a/buffering/circular_buffer.py`)
- Maintains a 20-second multi-rate rolling history across heterogeneous frequencies (100 Hz IMU, 64 Hz PPG, 4 Hz EDA, 1 Hz Temp).
- Automatic timestamp deduplication for 50% overlapping 2-second windows.
- Context extraction captures exactly **5 seconds pre-event** and **2 seconds post-event** (7-second window) upon trigger firing.
- Memory consumption: Peak RAM is **89.9 KB**, fitting within the Nordic nRF52840's 256 KB SRAM constraint.

### 3.2 DSP Trigger Engine (`phase-a/triggers/dsp_triggers.py`)
Six lightweight, adaptive statistical signal triggers:
1. `AccelMagnitudeTrigger`: Peak magnitude detection ($|a| > \theta_{mag}$).
2. `MotionVarianceTrigger`: Adaptive variance of acceleration magnitude tracking dynamic movement transitions.
3. `GyroMagnitudeTrigger`: Rotational angular velocity detection ($|\omega| > \theta_{gyro}$).
4. `PpgSignalQualityTrigger`: Optical SNR and clipping/artifact ratio detection.
5. `HeartRateDeviationTrigger`: Exponential Moving Average (EMA) baseline tracking for physiological spikes/drops ($|HR - \overline{HR}| > \Delta_{HR}$).
6. `EdaChangeTrigger`: Phasic conductance rise slope detection ($d\text{EDA}/dt$).

### 3.3 Event Manager & Queue (`phase-a/engine/event_manager.py`, `phase-a/buffering/event_queue.py`)
- Handles trigger merging and cooldown deduplication (2.0s cooldown) to prevent redundant event records.
- Extracts contextual $[T-5\text{s}, T+2\text{s}]$ window and pushes to prioritized `EventQueue` (with urgent event fast-path).

### 3.4 Transmission Policy Benchmark (`phase-a/benchmark_policies.py`)
Results evaluated on real human recordings (PAMAP2 subject101):
```
================================================================================
POLICY                         | WAKEPOINTS  | PAYLOAD      | PAYLOAD SAVINGS | RADIO SAVINGS
--------------------------------------------------------------------------------
Continuous Streaming           | 50 wakeups  |  449.2 KB    |   0.0%          |   0.0%      
Periodic Batching (K=5)        | 10 wakeups  |  449.2 KB    |   0.0%          |  80.0%      
Threshold-Triggered            | 0 wakeups   |    0.0 KB    | 100.0%          | 100.0%      
DSP Event-Triggered (Ours)     | 1 wakeups   |   24.3 KB    |  94.6%          |  98.0%      
================================================================================
```

### 3.5 Automated Test Verification
- All **17/17 unit & integration tests passing** (`python -m unittest discover -s phase-a/tests`).

## 4. Tiny 1D CNN Activity Classifier

- Primary benchmark and task: **UCI HAR, six activity classes**, with the output named `activity_class`.
- Activity classification remains separate from event detection. The existing DSP trigger engine remains the event-detection baseline; the CNN has no event or anomaly head.
- Existing schema, quality states, and UCI HAR/PAMAP2/WESAD adapters are preserved. Input preprocessing carries accelerometer and gyroscope signals plus per-sample validity masks; normalization is fitted from valid training samples only.
- Participant split (seed 42): **19 train / 5 validation / 6 test subjects**, with no participant overlap; 6,513 / 1,711 / 2,075 windows respectively.
- Training completed in **50 epochs**, selecting epoch 42 by validation loss. Held-out test results: **79.52% accuracy**, **0.7957 macro F1**. Per-class results and confusion matrix are in `phase-a/artifacts/student_evaluation_report.json`.
- FP32 resource accounting: **7,302 parameters**, **506,208 MACs/window**, **37,016-byte static activation upper bound** (12,800-byte largest individual activation), **29,208 bytes of FP32 weights**, and **131,352-byte saved `.keras` file**. Latency and energy were not measured.
- Saved model: `phase-a/student/checkpoints/tiny_1d_cnn_uci_har_fp32.keras`.
- New student tests and existing Phase A tests pass: **22/22 total** (`python -m unittest discover -s phase-a/tests -v`). Standalone evaluation reproduced the training-run test metrics.

## 5. INT8 Quantization and Deployment Export

- Converted the existing FP32 checkpoint with TensorFlow Lite full-integer post-training quantization and strict `TFLITE_BUILTINS_INT8` operators.
- Calibration used **256 windows from all 19 training participants**. Validation and test participants were not used. Input normalization was recomputed from training participants only.
- Held-out comparison uses the exact same **2,075 windows from the 6 test participants** as the FP32 evaluation. FP32: **79.52% accuracy / 0.7957 macro F1**. INT8: **79.33% accuracy / 0.7940 macro F1**. Change: **-0.19 percentage points accuracy / -0.0017 macro F1**. Prediction agreement: **2,054/2,075 (98.99%)**.
- Dequantized softmax probability error: **MAE 0.00267**, **RMSE 0.01202**, maximum absolute error **0.21056**. The worst case was a SITTING window where FP32 predicted SITTING and INT8 predicted STANDING; the STANDING probability changed from 0.414 to 0.625. Per-class precision/recall and both confusion matrices are in `phase-a/artifacts/quantization_report.json`.
- Actual files: **18,568-byte** `model_int8.tflite` and **116,279-byte** `model_int8.h` containing the exact model bytes as `g_model_int8`.
- TFLite I/O: input `[1, 100, 12]` INT8, scale **0.06036198**, zero point **-4**; output `[1, 6]` INT8, scale **0.00390625**, zero point **-128**. Activations and weights are INT8; convolution/dense biases are INT32. The report includes scales and zero points for each tensor.
- Model resources: **7,302 parameters**, **506,208 MACs/window**, **7,200 bytes of INT8 weight tensors**, and **408 bytes of INT32 bias tensors**. TFLite file size above includes FlatBuffer metadata and quantization parameters.
- Emitted ops: `EXPAND_DIMS`, `CONV_2D`, `RESHAPE`, `MAX_POOL_2D`, `MEAN`, `FULLY_CONNECTED`, and `SOFTMAX`. These are present in the TFLite Micro builtin resolver, including integer reference kernels for this model's quantized compute path. The report records the operator list and compatibility check. A Cortex-M4F/TFLM firmware build and invocation have not been performed; CMSIS-NN acceleration, latency, RAM, and energy remain for Step 6.
- Artifacts and scripts: `phase-a/student/model_int8.tflite`, `phase-a/student/model_int8.h`, `phase-a/student/quantize.py`, `phase-a/student/evaluate_quantized.py`, and `phase-a/artifacts/quantization_report.json`.
- Full test suite: **28/28 passing** (`python -m unittest discover -s phase-a/tests -v`), including conversion, int8 inference, I/O and tensor types, train-only calibration provenance, exact C-header payload, and test-set agreement checks.

## 6. Zephyr + TensorFlow Lite Micro Integration

- Compatibility inspection found that `virtual-watch/` originally had only the Renode machine script and a floating Docker image; there was no Zephyr application, west dependency lock, TFLM integration, or build/test pipeline. Step 6 adds these while leaving the Phase A model and sensor/data pipeline unchanged.
- Target: Zephyr **4.5.0**, board `nrf52840dk/nrf52840`, TensorFlow Lite Micro Zephyr `zephyr-v4.5.0`, CMSIS-NN and CMSIS-DSP at the revisions in `virtual-watch/dependencies.lock.yml`. The Zephyr build image and Renode image are pinned by digest. Toolchain: Zephyr SDK **1.0.1**, `arm-zephyr-eabi-gcc 14.3.0`.
- The firmware imports `phase-a/student/model_int8.h` directly and checks the model schema and INT8 input/output shapes, scales, and zero points before inference. CMSIS-NN kernels are enabled; the model's seven operators are registered in TFLM.
- Clean build succeeded and emitted `virtual-watch/firmware/build/zephyr/zephyr.elf` and `zephyr.hex`. Linked firmware uses **142,780 bytes estimated Flash** (text + data) and **75,467 bytes static RAM** (data + bss), within the nRF52840's 1 MiB Flash / 256 KiB SRAM limits. The debug ELF file size is not used as the Flash estimate.
- Renode executed the firmware on the existing nRF52840 machine configuration. UART reported `INFERENCE_STATUS=OK` after allocation and invocation. TFLM arena requirement measured by allocator: **9,460 bytes used** of **65,536 bytes reserved**, leaving **56,076 bytes free**. The test input is an all-zero normalized window, so this verifies integration/inference execution, not held-out classification accuracy.
- Automated checks: Renode UART integration **1/1 passed** and Python contract/artifact tests **4/4 passed**. Renode logs warnings/errors for several unimplemented peripherals, including PPI registration; the tested boot and inference completed despite those emulator messages.
- MCU latency and energy were not measured. Arena usage is from the TFLM allocator in Renode, not a physical MCU RAM profiling run. See `virtual-watch/README.md` and `virtual-watch/firmware/build/memory_report.json` for reproducible commands and details.

## 7. Embedded Inference Validation and Performance Profile

- Added `virtual-watch/scripts/export_test_vectors.py`. It reloads the locked UCI HAR subject split, fits normalization on training participants only, preserves the `[1,100,12]` channel order and validity masks, and quantizes with the existing INT8 scale **0.0603619814** / zero point **-4**. It exports all **2,075** held-out windows from subjects `sub_09`, `sub_10`, `sub_16`, `sub_18`, `sub_24`, and `sub_28` with Python TFLite INT8 outputs.
- The firmware embeds six deterministic test windows, one per activity class, because embedding the complete input set would require about 2.49 MB and exceed nRF52840 Flash. All six embedded firmware INT8 output tensors exactly matched Python TFLite; predicted class IDs also matched **6/6**. One selected WALKING_UPSTAIRS window is predicted as WALKING_DOWNSTAIRS by both runtimes. The six sample rows and complete test-set archive are in `virtual-watch/testdata/parity_report.json` and `uci_har_test_int8.npz`.
- TFLM arena allocation remained **9,460 bytes** of the **65,536-byte** static arena. The Zephyr main-thread stack sentinel sampled **1,936 bytes used** from a 4,096-byte stack after inference (2,160 bytes unused). This is an emulator stack high-water sample, not physical-board instrumentation.
- Cortex-M DWT `CYCCNT` is not implemented in the current Renode nRF52840 platform. The firmware therefore records `k_cycle_get_32()` around `Invoke`; Renode reports **546–547 RTC timer ticks** (about **16.66–16.69 ms** at 32.768 kHz). This is coarse simulated timer latency, not CPU cycle count and not real MCU latency. CPU cycle count and energy remain unmeasured; energy is not estimated without a calibrated power model.
- Step 7 was profiled before the Step 8 pipeline buffers were added. The current application footprint and its actual buffers are reported in the Step 8 section below.
- Step 7 parity remains **6/6 exact output tensors** and **6/6 predicted classes** for the six embedded held-out windows. The complete 2,075-window held-out split remains in the Python archive and was not embedded in flash.

## 8. Full Wearable Pipeline Integration

- Added a fixed-storage Zephyr pipeline for all nine locked schema modalities, retaining the existing Phase A sensor IDs, quality codes, validation rules, and model preprocessing. Accelerometer/gyroscope 50 Hz records are aligned into masked `[1,100,12]` INT8 windows using the existing scales and normalization. The unchanged Phase A CNN emits `activity_class`; DSP triggers remain the event-detection baseline.
- The event path captures 5 seconds before and 2 seconds after the DSP trigger, merges overlapping triggers, attaches nearby activity context, and retains one context slot plus one bounded queue descriptor. The deterministic UART mock transport records retry and delivery outcomes. A busy retained slot counts later events as saturation; it does not report them as delivered.
- Clean Zephyr build passed for `nrf52840dk/nrf52840`, emitting ELF and HEX. Linker use: **316,652 bytes Flash** (30.20% of 1 MiB) and **228,800 bytes SRAM** (87.28% of 256 KiB), leaving **33,344 bytes**. The linker RAM already includes the 64 KiB TFLM arena, the pipeline object, and the 8 KiB main stack.
- Renode measured TFLM arena use at **9,460 / 65,536 bytes**. The pipeline reports **99,072 bytes** of sensor rings, **49,824 bytes** for event context, **149,184 bytes** for the complete pipeline object, and a **144-byte** queue/event descriptor. These are runtime `sizeof` values and are included once in linker RAM.
- The full 20-second all-modality buffer estimate from the schema is **141,547 bytes**. The current firmware keeps ECG and GPS in 7-second on-demand staging rings. Extending those rings to 20 seconds adds **42,614 bytes**, projecting linker RAM to **271,414 bytes**, or **9,270 bytes over** the nRF52840 limit. Thus full-duration ECG+GPS history does not fit alongside the current application and arena; the current bounded on-demand implementation does fit.
- Renode replay validated normal motion, activity-only inference, invalid and degraded quality, missing gyroscope masks, buffer wraparound, DSP PPG/EDA/gyro triggers, trigger merge, 5/2-second context, queue saturation, retry/delivery, and deterministic replay. The event window contained **351 accelerometer and 351 gyroscope samples**. The four Robot integration tests passed.
- Python TFLite and firmware outputs matched exactly for **6/6** held-out vectors, covering all six activity classes. Renode reports **544–548 RTC ticks** (**16.601–16.723 ms**) around `Invoke`; the clock is an emulated 32.768 kHz RTC, not a CPU cycle counter or physical MCU latency measurement. The Zephyr stack sentinel estimated **4,320 bytes peak use** of 8,192 bytes with **3,872 bytes minimum unused**, in Renode only. Energy was not measured or estimated.
- Automated checks: Phase A suite **28/28 passed**, virtual-watch contract suite **10/10 passed**, and Renode integration **4/4 passed**. Run the reproducible sequence in `virtual-watch/README.md` or `virtual-watch/scripts/run_all_tests.sh`.
- Phase B Step 9 remains paused under the current research direction; the active next work is the SensorLM/multitask milestone Stage 2, documented in Section 10.

## 9. WESAD Dataset Installation Check

- The local WESAD source archive is present and passed ZIP CRC validation. It contains the 15 available subjects (S2–S17, excluding S12).
- All 15 extracted subject pickle files match their archive sizes. The incomplete S6 pickle was restored from the local archive and verified during extraction; no second download was needed.
- WESAD remains an independent physiological-label dataset and was not mixed into UCI HAR training.

## 10. SensorLM Multitask Research Milestone — Stage 1 Audit

- Stage 1 repository/dataset audit is complete. See `phase-a/artifacts/research_dataset_suitability_report.md` for local inventory, license/access review, dataset recommendations, SensorLM availability, and the proposed shared-student architecture.
- Reuse the existing extracted UCI HAR, PAMAP2, and WESAD data, adapters, activity checkpoints, split logic, reports, and firmware test vectors. No duplicate datasets were downloaded or regenerated. The local `phase-a/datasets/processed/` directory is empty, so future caches should be created only when needed and versioned by split/preprocessing configuration.
- The workspace contains no official pretrained SensorLM weights. The root-level `sensorlm/` package is a custom randomly initialized demo with synthetic data, not a verified pretrained SensorLM teacher. No result may be called SensorLM-distilled until actual official weights are acquired and loaded.
- At the time of this initial audit, BIDSleep/PPG-DaLiA had not been installed. The user subsequently supplied both datasets under `D:\Datasets`; their observed state and integrity results are recorded in Section 11 and `phase-a/artifacts/dataset_integration_report.md`.
- Keep UCI HAR, PAMAP2, WESAD affect, BIDSleep sleep-stage, and PPG-DaLiA HR label spaces independent. Section 11 records the WESAD ECG-reference feasibility check; it is not a clinical event target.
- Added `phase-a/student/create_split_manifests.py` and `phase-a/artifacts/participant_split_manifests.json`. The manifest assigns participants before overlapping window generation: UCI HAR 19/5/6, PAMAP2 6/1/2, WESAD 10/2/3 (train/validation/test). UCI HAR IDs were checked against the existing training split and match exactly.
- The initial Stage 2 feasibility items were completed after the new data became available; see Section 11. The event-trigger policy remains separate from student task heads, with the existing DSP engine as the baseline.

## 11. Dataset Integration: BIDSleep, PPG-DaLiA, and WESAD HR Reference

- Inspected the actual dataset locations before adapter work. BIDSleep is extracted at `D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1` (47 participants, 253 nights, 27.92 GiB); PPG-DaLiA is the existing `D:\Datasets\data.zip` archive (15 participants, 2.67 GiB compressed, 22.48 GiB expanded) and is read directly without extraction. Original dataset files were not changed.
- Added a night/epoch streamed BIDSleep adapter and a participant-at-a-time PPG-DaLiA archive adapter. Original annotations, units, sample rates, timestamp provenance, missingness, and quality masks are retained. PPG-DaLiA ECG is reference-only; HR targets are distinct from input signals.
- Full integrity scan: BIDSleep 761/761 official checksums matched; all 253 nights had expected files. The 506 CSVs contain 406,175,524 rows and six non-finite numeric cells (five motion, one HR); the adapter preserves these as NaN with dropped masks. PPG-DaLiA outer ZIP and all 15 nested E4 ZIPs passed CRC, all 15 participant pickles loaded, all HR label/window lengths aligned, and all scanned arrays were finite.
- Added deterministic seed-42 participant splits before window generation: BIDSleep 30/8/9 participants (train/validation/test), PPG-DaLiA 10/2/3. Existing UCI HAR, PAMAP2, and WESAD manifests were preserved: 19/5/6, 6/1/2, and 10/2/3 respectively. Split disjointness and completeness are tested.
- Added chunked WESAD ECG R-peak HR reference extraction. Matching against corrected PPG-DaLiA S1 R-peaks within 100 ms gave 97.320% precision, 99.755% recall, F1 98.522%. WESAD S2 smoke-window HR values are plausibility-checked and degraded targets masked. This remains a non-clinical, incomplete validation; affect labels are not clinical event labels.
- Tests: dataset integration **6/6 passed**; existing adapters **3/3 passed**. Full BIDSleep scan took 253.98 seconds with 174.7 MiB peak working set. PPG-DaLiA CRC and all-participant audit took 184.72 seconds with 1,600.8 MiB peak working set. Details, label/window counts, modalities, units, resource observations, and limitations: `phase-a/artifacts/dataset_integration_report.md`; machine-readable source audit: `phase-a/artifacts/dataset_source_verification.json`.
- Remaining before model development: decide task-specific model/input policies without combining label spaces; evaluate WESAD HR references across participants before using them as trusted targets. No model training/distillation was started. No verified pretrained SensorLM checkpoint is available; any distillation claim remains blocked on obtaining and verifying real pretrained weights.

## 12. Phase 2.1–4 Continuation (2026-12-09)

- Phase 2.1 audit found no confirmed UCI HAR label/split/task-ID defect and performed no tuning. The earlier 48.10% distilled UCI HAR result is not directly comparable to the Phase A CNN's 79.52% because their inputs differ. See `phase-a/artifacts/accuracy_correction_report.md`.
- Phase 3 completed from the preserved distilled checkpoint. Train-only calibration used 512 windows; saved strict INT8 TFLite is 90,584 B, with 57,214 deployed parameters, 2,449,152 MACs/window, and zero float operators. Same-window test evaluation: UCI HAR 0.5181 accuracy/0.4965 macro-F1 (95.90% prediction agreement); PAMAP2 0.1949/0.1035 (91.28%); BIDSleep 0.3779/0.1583 (98.32%); PPG-DaLiA HR MAE/RMSE 9.503/13.979 bpm. Details and per-class metrics: `phase-a/artifacts/slip_multitask_quantization_report.md` and adjacent JSON.
- Phase 4 completed in the separate `virtual-watch/firmware_multitask/` app. Zephyr build succeeded; Renode booted and invoked all 26 held-out vectors. Task-specific prediction/HR agreement was 25/26; the one UCI HAR difference is a near-tied quantized top-logit case (class 0 vs class 2, one LSB). This is partial, not full, parity.
- Measured link footprint: 391,008 B Flash and 145,152 B RAM; TFLM arena use 35,840/131,072 B; simulated stack peak 2,824/8,192 B. Renode configured-clock timing averaged 11,044 ticks (337 ms), strictly simulation-only. No physical MCU latency, RAM, or energy was measured.
- Tests: new quantized deployment checks **5/5 passed**; existing Phase A full-integer conversion checks **6/6 passed**; experimental Renode Robot inference/parity case **1/1 passed** (asserts and records the 25/26 result). Existing Phase A pipeline integration was previously **4/4 passed** and was left unchanged.
- Validation report: `phase-a/artifacts/slip_multitask_firmware_validation.md`. Existing Phase A model, schema, adapters, DSP and firmware were not modified. Stop after Phases 2.1–4; BLE, transmission policy, physical energy, and later phases are out of scope.

## 13. SLIP Teacher Audit and Efficient Student Decision Gate (2026-12-09)

- Audited the existing 399,716-window/3,173-shard five-dataset cache. All shards passed finite embedding, metadata/label alignment, quality-mask and sample-ID uniqueness checks; participant manifests are disjoint and complete. No data or cache regeneration occurred.
- Re-evaluated the original UCI HAR CNN with its original preprocessing and held-out participants: **79.52% accuracy / 0.7957 macro-F1**, matching the reference. Cached train/validation/test probabilities, soft-logits, predictions and exact sample IDs for later controlled distillation.
- Frozen SLIP linear probes (test): UCI HAR **61.93% / 0.6206 macro-F1**; PAMAP2 **49.25% / 0.3056**; BIDSleep **31.65% / 0.2590**; PPG-DaLiA HR **15.19 bpm MAE / 19.83 RMSE**. Frozen-embedding MLP pilots improved UCI validation macro-F1 by 0.061 and HR validation MAE by 1.94 bpm; MLP test UCI was 65.54% / 0.6623 and HR was 13.02 bpm MAE. The specialist CNN/current multitask HR model remain stronger on their tasks.
- Decision: retain frozen SLIP; encoder adaptation is not justified because cheap frozen-feature heads do not show that encoder updates help and cache regeneration is costly. Evidence supports a **small UCI-only CNN soft-logit student pilot**; combined SLIP+CNN distillation should wait for that result. No full student training or encoder adaptation was started.
- Current multitask A/B and INT8 results were reused, not rerun. No causal multitask-interference diagnosis is established. All original checkpoints, caches, schema, adapters, INT8 exports and firmware remain unchanged.
- Deliverables, hashes, metrics, reproduction scripts, failed/fixed invocation record and experiment CSV: `phase-a/experiments/slip_teacher_audit_20261209_01/` (`AUDIT_REPORT.md`, `TEACHER_EVALUATION.md`, `SLIP_ADAPTATION_REPORT.md`, `STUDENT_EXPERIMENTS.md`). New scripts pass `py_compile`; no full test suite was rerun.

## 14. BIDSleep Storage, GPU Readiness, and Two-Student Architecture (2026-12-10)

- BIDSleep pre-deletion inventory: **1,063 files / 29,983,842,434 B (27.92 GiB)**; **0** byte-identical duplicate groups; official hashes **761/761** matched. After cleanup, data files remain for the 10 selected participants; participant directories were not removed. The untouched audit manifests preserve the original inventory.
- Created `D:\Datasets\BIDSleep_subset_10` as same-volume NTFS hard links, preserving the original seed-42 split membership as 6 train / 2 validation / 2 test. Final participants: train Bidslab55/Bidslab50/Bidslab06/Bidslab18/Bidslab13/Bidslab30; validation Bidslab11/Bidslab14; test Bidslab07/Bidslab56. Adapter scan passed on 48,651 windows / 56 nights; all five scored classes appear in each split. Existing unknown labels, timestamps, metadata and masks are retained.
- Bidslab49 was excluded from the subset after adapter audit found 31.1% of epochs lacked accelerometer data; same-split replacement Bidslab50 had 0.2% missing accelerometer epochs and 0.1% missing HR epochs. In the final subset, 100% of present sensor cells have valid masks; missing streams remain missing. Adapter scan 294.19 s, 98.92 MiB peak working set.
- Post-delete verification: exact approved manifest removed **825/825** files; no unlink failures. Immediate D: free-space increase was **23,571,193,856 B (21.95 GiB)**. The 238 retained subset/source files still match the manifest hashes and remain hard links; no subset or metadata path was deleted.
- Post-delete adapter scan passed **48,651 windows / 56 nights**, **311.36 s**, **99.3 MiB** peak working set. All five scored stages remain in each split. Reduced-subset tests passed **3/3**; dataset integration tests passed **6/6** after adapting the BIDSleep integration test to the retained subset instead of deleted Bidslab00.
- Remaining BIDSleep payload is **6,413,326,054 B (5.973 GiB)**; source and subset are hard-linked, so this is one physical payload, not two copies. After CUDA environment installation, D: had **20,613,988,352 B** free.
- Native GPU environment: isolated `D:\venvs\wearable-torch-cu128`, Python **3.12.6**, PyTorch **2.11.0+cu128** / CUDA runtime **12.8**, installed from the [official Windows pip CUDA selector](https://pytorch.org/get-started/locally/). GTX 1650, compute capability **7.5**, driver **592.27**, 4,096 MiB VRAM; CUDA availability, matrix multiply and a small forward/backward pass passed. Peak allocated/reserved VRAM: **21,332,480 / 27,262,976 B**; `nvidia-smi` showed 103 MiB used after verification. No full training, TensorFlow install, WSL configuration, or Toolkit install was performed.
- NormWear official source has broad modality overlap, but its local model API fixes four channels, one rate per call, and no validity mask. The required fair mapping is unresolved; no local source/checkpoint exists, and no probe was run. Final deployed architecture is exactly two students: masked multimodal semantic encoder and event-trigger controller. Original UCI CNN is teacher/benchmark only.
- Event benchmark on 50 PAMAP2 subject101 windows: continuous 50 wakes/449.2 KB; batch-5 10/449.2 KB; threshold 0/0 KB; DSP 1/24.3 KB. Simulation payload/wakeup counts only; no ground-truth event precision/recall or physical energy claim. Full detail and remaining gates: `phase-a/experiments/bidsleep_reduction_20261210/BIDSLEEP_STORAGE_REPORT.md` and `FINAL_ARCHITECTURE.md`.

## 15. Bounded NormWear Comparison Sprint (2026-12-10)

- Official NormWear v1.0.0 checkpoint was SHA-verified and loaded strictly (261/261 tensors; 136.1M parameters). The upstream wrapper silently ignores this release's bare state dict; a strict-load smoke test replaced the initial shape-only smoke.
- Frozen probes use existing split manifests and exact held-out IDs: WESAD affect (48 windows) NormWear 0.3125/0.2841 accuracy/macro-F1 vs SLIP 0.2500/0.2458; PAMAP2 activity (96) NormWear 0.2188/0.1054 vs SLIP 0.2604/0.1692. Tiny, modality-mismatched exploratory sample; no teacher selection.
- Only valid finite three-axis accelerometer data was supplied to NormWear. PPG-DaLiA was excluded due listed pretraining overlap; WESAD affect is not clinical event labeling. Existing SLIP cache and source datasets were not modified.
- Student 1 temporal architecture is specified in the sprint report; no full training. Student 2 remains the existing DSP baseline pending non-clinical event labels. No firmware/QAT change or physical performance/energy claim.
- Report, metrics, configs, scripts, feature shards and probe checkpoints: `phase-a/experiments/overnight_research_sprint_20261210_01/`.

## 16. Final Student 1 A/B/C and two-component validation

- Validation-selected Student 1 is B_SLIP. A/B/C used eight task-balanced epochs and existing participant-isolated caches; BIDSleep was restricted to the verified 6/2/2 subset. Held-out FP32 metrics: UCI HAR .5735 accuracy/.5834 macro-F1; PAMAP2 .2040/.0795; sleep .3634/.1066; PPG-DaLiA HR 16.69 MAE/21.97 RMSE bpm.
- Full-int8 TFLite is 120,512 B with 107,340 source/64,440 deployed parameters and 7,167,488 MACs/window. Participant-balanced train-only calibration did not prevent significant UCI/PAMAP2/HR degradation. QAT is required before deployment consideration.
- Student 2 remains the DSP-candidate routing policy; no validated event labels support learned event detection. Existing DSP 50-second traffic simulation remains 1 wakeup/24.3 KB vs continuous 50/449.2 KB; this is not event accuracy or energy measurement.
- Isolated firmware source and ten held-out vectors are in `virtual-watch/firmware_final/`. Docker Desktop launched but its engine pipe remained unavailable; no build, ELF/HEX, arena, flash/RAM, or Renode result is claimed.
- Detailed actual results, per-class metrics, confusion matrices, quantization errors and blockers: `phase-a/artifacts/final_execution_report.md`; scripts/checkpoints/JSON: `phase-a/experiments/final_execution_20261210_02/`.
