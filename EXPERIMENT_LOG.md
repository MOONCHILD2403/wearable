# Experiment Log

## Phase 2.1 — 2026-12-09
- Audit: UCI HAR label IDs/mapping, cached task IDs, participant manifests, and held-out class counts.
- Result: no confirmed code defect; all 2,075 UCI HAR test labels match the existing six-class encoding; no participant or dataset label-space changes.
- Training: none (strict one-pass correction limit; no obvious bug found).
- Selected checkpoint: `phase-a/student/checkpoints/slip_multitask_distilled.pt`; validation-loss selection from existing run; 139,774 parameters; 567,215 bytes.
- Report: `phase-a/artifacts/accuracy_correction_report.md`.

## Phase 3 — initial PTQ candidate
- Source checkpoint: selected distilled student above; original checkpoint unchanged.
- Converter: TensorFlow Lite 2.21.0; strict `TFLITE_BUILTINS_INT8`; 512 deterministic calibration windows from train-split participant shards only.
- Candidate: `phase-a/student/slip_multitask_int8.tflite` (88,424 bytes at first export; includes four task heads, excludes unused 640-D projection head).
- Converter operator coverage: 0 float operators; operators include `GELU`, `RSQRT`, `SQUARED_DIFFERENCE`, shape/reshape/transpose, convolution, and fully connected.
- Float port parity: maximum absolute output difference <= 1.8e-5 across activity, sleep, and HR heads.
- Initial full held-out test evaluation: severe PTQ degradation (details in `phase-a/artifacts/slip_multitask_quantization_evaluation.json`); candidate is not selected/validated for deployment. Continue with one quantization-aware correction and TFLM kernel audit.

## BIDSleep storage audit, GPU environment, and architecture — 2026-12-10
- Full inventory streamed/hashes: 1,063 files, 29,983,842,434 B; zero exact duplicate groups; official checksum file revalidated 761/761. Source contents were not written; retained file link counts increased due to hard links.
- Built `D:\Datasets\BIDSleep_subset_10` via NTFS hard links, 6/2/2 from existing participant splits. Final test/val/train label coverage includes WAKE/N1/N2/N3/REM. Adapter validated 48,651 epochs from 56 nights in 294.19 s, 98.92 MiB peak RSS. Bidslab49 was replaced by Bidslab50 after participant-level missingness inspection.
- Tests passed: reduced-subset unittest 3/3; existing dataset-integration unittest 6/6. Attempt to invoke pytest failed because pytest is not installed; no package was added.
- Proposed deletion only: 825 named paths, 23,570,516,380 B allocated, estimated 21.95 GiB recovery; no deletion performed. Wait for explicit approval.
- Environment: Python 3.12.6, TF 2.21 and PyTorch 2.11 CPU-only; CUDA Toolkit 12.3 and NVIDIA driver 592.27 present; no user WSL distribution, no GPU detection. Install deferred: estimated setup is 8–10 GB; C: has 12.63 GB, D: 4.54 GB free, leaving little safety margin on C:.
- Architecture note establishes exactly two deployed models. NormWear exact preprocessing/checkpoint compatibility unavailable; no comparison/probe run per AGENTS.md. DSP baseline replay produced 1 wakeup/24.3 KB versus continuous 50/449.2 KB on one 50-second PAMAP2 stream; no event labels or energy metrics.
- Reports and reproducible scripts: `phase-a/experiments/bidsleep_reduction_20261210/`.

## Approved BIDSleep cleanup and native CUDA PyTorch verification — 2026-12-10
- Final pre-delete gate: exact plan/manifests read; **825/825** proposed files existed, matched size/hash, and had single-link status. No selected participant/shared metadata or retained-manifest path overlapped. All **238** retained source/subset files matched hashes. Pre-delete subset scan passed.
- Deleted only the exact 825 manifest paths; no unlink failures. Immediate D: free space rose from **4,544,585,728 B** to **28,115,779,584 B**, an observed increase of **23,571,193,856 B (21.95 GiB)**. Remaining BIDSleep payload is **6,413,326,054 B (5.973 GiB)** unique physical allocation because source/subset entries are hard links.
- Post-delete subset scan passed: **48,651** windows, **56** nights, **311.36 s**, **99.3 MiB** peak working set; WAKE/N1/N2/N3/REM remain represented in train/validation/test. Subset tests **3/3 passed**. Dataset integration tests initially exposed the stale hard-coded Bidslab00 fixture after its approved deletion; the test now uses a retained participant/night and passed **6/6**. No adapter, labels, split manifests, cache or model changed.
- Installed the official PyTorch Windows pip CUDA 12.8 wheel in `D:\venvs\wearable-torch-cu128`, with pip cache on D:. Result: Python **3.12.6**, torch **2.11.0+cu128**, CUDA runtime **12.8**. GTX 1650 capability **7.5**, driver **592.27**, 4,096 MiB VRAM. CUDA availability, 512×512 matrix multiply, and small forward/backward optimizer pass passed; peak allocated/reserved GPU memory **21,332,480 / 27,262,976 B**. Full training not started; no TensorFlow/WSL/Toolkit changes.
- Audit artifacts, full deletion manifest, exact deleted-path digest/list, and verification scripts remain in `phase-a/experiments/bidsleep_reduction_20261210/`.

## Bounded NormWear Comparison Sprint — 2026-12-10

- Audited official NormWear v1.0.0 source and release. The 544,579,503-byte checkpoint SHA-256 is recorded in the run bundle and all 261 backbone state tensors loaded strictly. The upstream wrapper expects a nested key and silently catches the release's bare-state-dict format; the smoke test was corrected to avoid random-weight inference.
- Extracted a bounded set of valid, real three-axis accelerometer windows participant by participant. WESAD native 32 Hz and PAMAP2 native 100 Hz were resampled to 65 Hz, linearly detrended, and smoothed per the paper. Existing split manifests and SLIP cache were unchanged. PPG-DaLiA was excluded because the NormWear paper lists it in pretraining.
- Exact held-out test IDs (48 WESAD / 96 PAMAP2) were identical for both frozen teachers. WESAD affect: NormWear 0.3125 / 0.2841 accuracy/macro-F1 vs SLIP 0.2500 / 0.2458. PAMAP2 activity: NormWear 0.2188 / 0.1054 vs SLIP 0.2604 / 0.1692. Small exploratory samples and different teacher input modalities limit interpretation; no teacher selection was made.
- Reused historical DSP replay: continuous 50 wakes / 449.2 KB, batch-5 10 / 449.2 KB, threshold 0 / 0 KB, DSP 1 / 24.3 KB on a 50-second stream. Event precision/recall and physical energy remain unavailable without ground-truth events and hardware measurement.
- Student 1 architecture is specified only; no student training. Student 2 remains DSP-first pending labeled non-clinical event relevance/cost targets. Report, metrics, configs, scripts, feature cache and per-epoch probe checkpoints are in `phase-a/experiments/overnight_research_sprint_20261210_01/`.

## Final Student 1 A/B/C and two-component validation — 2026-12-10

- Completed corrected A/B/C training in `phase-a/experiments/final_execution_20261210_02/`; only the approved 6/2/2 BIDSleep subset was used. The invalid `_01` attempt that included broader BIDSleep cache participants was stopped before test access and preserved with an invalid-run marker.
- B_SLIP was selected using the saved validation score. Test metrics, exact ID digests, per-class reports, and same-window INT8 metrics are in `selected_test_evaluation.json` and `quantized_test_evaluation.json`.
- INT8 participant-balanced calibration remained training-only; conversion is full integer, 120,512 bytes, zero floating-point operators, 64,440 deployed parameters and 7,167,488 MACs/window. Test degradation is large for UCI/PAMAP2 and HR; QAT remains open.
- Added isolated final Zephyr source, export headers, ten test vectors, and DSP routing tests. Python policy tests passed. Docker engine unavailable; firmware build and Renode execution did not occur.
- Updated the dataset source and BIDSleep integration fixture to use the retained subset. Initial full-suite failures from the deleted original path and stale Step 9 assertion were fixed; corrected suite rerun is required.

## Custom Teachers → FP32 Student 1 — 2026-12-10

- Trained random-init Activity (UCI HAR + PAMAP2), Sleep (approved BIDSleep subset), HR (PPG-DaLiA), and WESAD affect specialists sequentially with train-only fitting, class-aware/masked supervision, validation checkpoint selection, and no test access during training.
- Generated exact-ID custom teacher logits/features and masked statistical/structural targets for train/validation only. No pretrained SensorLM weights/logits or existing SLIP embeddings were used.
- Matched shared Student 1 A/B runs used the same architecture, fixed participant splits, task-balanced batches, seed and validation score. A selected at epoch 14 (0.5127558); B selected at epoch 16 (0.5082141). A checkpoint is saved as `phase-a/experiments/custom_teachers_student_20261210_01/student1_selected_fp32.pt`.
- After selection, evaluated teacher/A/B on identical held-out IDs: UCI HAR n=2,075, PAMAP2 n=5,300, BIDSleep n=10,188, PPG-DaLiA HR n=11,797, WESAD affect n=9,062. Exact per-task ID hashes, confusion matrices, per-class precision/recall/F1 and majority/mean baselines are in the run's `heldout_test_evaluation.json`.
- Student A test results: UCI 0.6583 accuracy / 0.6894 macro-F1; PAMAP2 0.3808 / 0.2471; sleep 0.3036 / 0.2000; HR 12.1259 bpm MAE / 16.4201 RMSE; WESAD 0.4656 / 0.4017. B improves test UCI/PAMAP2/WESAD but worsens sleep/HR; validation selection remains A.
- Student 1 has 59,953 parameters; best variant checkpoint files are 261,573 bytes and the selected wrapper checkpoint is 260,749 bytes. A/B training took 19.1/25.6 minutes; peak process RSS 1.38/1.52 GiB and peak CUDA allocated 42.9/43.2 MiB. Specialist val/test reports and logs are kept in the run folder.
- Added reproducible `infer_student1.py` and report `phase-a/artifacts/custom_teachers_student1_fp32_report.md`. No Student 2, quantization, TFLite, firmware, Renode, or physical profiling was done.
