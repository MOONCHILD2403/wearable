# BIDSleep Storage Reduction and GPU Readiness Report

Audit date: 2026-12-10. The initial audit and subset creation did not rewrite source file contents. After the user's explicit approval, only the 825 manifest-listed files were unlinked; no directories, subset files, or unrelated paths were deleted. Retained source/subset entries remain same-volume NTFS hard links.

## BIDSleep inventory and exact duplicates

Source: `D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1` on NTFS `D:`.

- Before the approved cleanup, found 47 participants, 253 night directories and 1,063 files, totaling **29,983,842,434 logical bytes (27.92 GiB)**. Every file was SHA-256 hashed in streaming 8 MiB blocks. There were **zero byte-identical duplicate groups**. The source now retains the selected ten participants and root metadata.
- The 761 entries in the official `SHA256SUMS.txt` all matched the current source: **761/761**, no missing or mismatched checksums. The prior full audit also verified every checksum. Required night files were present; no file corruption was identified.
- Actual file-type totals: `.csv` 506 files / 29,983,421,241 B; `.mat` 253 / 132,541 B; `.html` 301 / 198,049 B; `.txt` 2 / 86,334 B; `.md` 1 / 4,269 B. The CSVs split into accelerometer/motion 253 / 29,945,327,602 B and HR 253 / 38,093,639 B. `file_manifest.csv` records each exact path, participant, night, split, modality, type, length, link count and hash; `participant_summary.csv` and `storage_audit.json` aggregate by participant, night, modality and file type.
- The 301 HTML files are directory listing pages and are not byte-identical duplicates. The adapter does not depend on them; all selected participant files, including these small pages, were retained in the subset for structural fidelity.
- The full dataset's prior CSV scan found six non-finite sensor cells (five motion, one HR) among 406,175,524 rows. The adapter preserves these as NaN with dropped-quality masks. The selected subset contains none of the six; missing epochs remain missing and are not zero-filled.

## Other local copies and generated data

- `D:\Datasets\BIDSleep` contains the single extracted source. `D:\Datasets` has no separate BIDSleep archive. `phase-a\datasets\raw\bidsleep` is empty.
- `cache\slip_emb\bidsleep` contains the existing derived SLIP embedding cache (218,277 windows), not a byte-identical raw copy. It is retained unchanged. No cache or experiment output was deleted.

## Quality-checked 10-participant subset

Participants were selected only from the existing seed-42 participant splits. The first train candidate, Bidslab49, had accelerometer data absent in **31.1%** of epochs and was replaced with Bidslab50, a train-split participant with all five scored stages and only **0.2%** accelerometer-absent epochs. Its HR-absent rate was 0.1%. The unchanged final grouping is:

| Existing split | Participants |
|---|---|
| Train (6) | Bidslab55, Bidslab50, Bidslab06, Bidslab18, Bidslab13, Bidslab30 |
| Validation (2) | Bidslab11, Bidslab14 |
| Test (2) | Bidslab07, Bidslab56 |

The subset adapter scan covered **56 nights / 48,651 epochs** in 294.19 seconds, with 98.92 MiB peak working set. All five scored sleep stages occur in every split. Unknown labels stay in the original `labels.mat` and continue to be masked by the existing adapter.

| Split | WAKE | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| Train | 3,271 | 1,816 | 9,948 | 4,783 | 7,109 |
| Validation | 1,110 | 977 | 4,047 | 2,117 | 2,815 |
| Test | 1,225 | 882 | 3,702 | 1,902 | 2,477 |

In the final linked scan, 73,856,377 accelerometer rows and 289,243 HR rows were present; all values carried valid masks, with no non-finite values or non-monotonic timestamps in present samples. There were 882 epochs with no accelerometer stream and 765 with no HR samples; these were left absent/masked. The candidate's 48,651 adapter windows had no malformed CSV rows, and all label files loaded.

The subset at `D:\Datasets\BIDSleep_subset_10` preserves the adapter's expected participant/night structure. **238 retained file entries** occupy **6,413,326,054 logical bytes (5.973 GiB)**, including root metadata. All retained files are NTFS hard links to the source files on the same volume. Post-delete hashes, size, file identity, and hard-link checks passed. Source and subset are aliases of one physical payload; they are not counted twice.

## Approved exact-file cleanup — completed

The user approved `proposed_deletion_manifest.csv`. Before unlinking, `predelete_safety_check.py` read the plan and manifests and confirmed exactly 825 unique proposed paths, every path present and matching its manifest size/hash, link count 1, no participant overlap with the 10-person subset, no retained-manifest overlap, and all 238 retained source/subset files present with matching hashes. The pre-delete subset adapter scan passed. `execute_approved_bidsleep_deletion.py` then unlinked only those exact manifest paths; no directory removal was used.

- Deleted: **825/825** paths, no unlink failures; removed logical and manifest-allocated bytes: **23,570,516,380 B (21.95 GiB)**.
- D: free immediately before deletion: **4,544,585,728 B**; immediately after: **28,115,779,584 B**; observed increase: **23,571,193,856 B (21.95 GiB)**. This is the actual volume free-space delta at unlink time.
- Post-delete audit found zero proposed paths remaining and verified all **238/238** retained entries against expected SHA-256 hashes and same-file hard-link identity. Remaining BIDSleep payload allocation: **6,413,326,054 B (5.973 GiB)**, including root metadata. The original source tree and subset point to the same file allocations.
- The original manifests, plan, and logs remain in this bundle. `deletion_execution_report.json` records the ordered deleted path list and its digest; `postdelete_storage_audit.json` records retained data and storage totals.

The original `README.md`, `LICENSE.txt`, `SHA256SUMS.txt` and root `index.html` are hard-linked into the subset unchanged. The full-source checksum file describes the original complete source tree; the subset's `SUBSET_MANIFEST.json` states this explicitly.

## Adapter validation and tests

- Pre- and post-delete full adapter passes against the hard-linked subset passed, each with 48,651 windows, 0 missing-label nights, 0 malformed rows, and all five stages represented per split. Post-delete: **311.36 s / 99.3 MiB** peak working set.
- Added `phase-a/tests/test_bidsleep_reduced_subset.py`: **3/3 passed** (split isolation and ten participants; retained file/hard-link integrity; adapter read and shape/timestamp checks on one epoch for each participant).
- Existing `test_dataset_integration.py` through `unittest`: **6/6 passed after updating its BIDSleep integration check** to use a retained subset participant/night rather than removed Bidslab00; missing/unknown-label behavior, manifest isolation and related adapters remain covered.
- `pytest` is not installed in the active Python environment (`No module named pytest`); no dependency was installed. The equivalent existing `unittest` suite was used.

## GPU environment audit

| Item | Observed |
|---|---|
| Windows | Windows 11 Home, build 22631; WSL2 version 2 is available through Docker Desktop, but `docker-desktop` is the only installed WSL distribution and is stopped. No Ubuntu/user distribution is installed. |
| Active Python | `C:\Python312\python.exe`, Python 3.12.6 |
| TensorFlow | 2.21.0, native Windows CPU build; `tf.config.list_physical_devices()` returned CPU only; build reports `is_cuda_build=False`. |
| PyTorch | Base `C:\Python312` remains 2.11.0 CPU-only. Isolated `D:\venvs\wearable-torch-cu128` has PyTorch **2.11.0+cu128** / runtime **12.8**; `torch.cuda.is_available()` true. |
| GPU / driver | NVIDIA GeForce GTX 1650, compute capability **7.5**, 4,096 MiB; driver 592.27; `nvidia-smi` reports CUDA compatibility 13.1. CUDA test passed; after test 3,833 MiB free / 103 MiB used. |
| Local CUDA toolkit | `nvcc` 12.3.103 is installed at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\nvcc.exe`; toolkit presence does not make the native TensorFlow build GPU-enabled. |
| System resources | C: had 12,608,524,288 B free at the environment check; D: had 4,544,585,728 B immediately before deletion and **20,613,988,352 B** after cleanup and CUDA environment installation. |

Installed native Windows CUDA PyTorch in a dedicated venv and package cache on D:. The wheel command follows the [official PyTorch Windows/Pip/CUDA selector](https://pytorch.org/get-started/locally/): `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`. It resolved torch **2.11.0+cu128**, torchvision **0.26.0+cu128**, and torchaudio **2.11.0+cu128** for Python 3.12. No separate CUDA Toolkit, TensorFlow, or WSL setup was installed or changed.

GPU verification passed: `torch.cuda.is_available()` is true, the device is NVIDIA GeForce GTX 1650 (compute capability 7.5), a 512×512 CUDA matrix multiplication returned finite values, and a small `nn.Sequential` forward/backward/optimizer step completed with finite loss. Peak allocated/reserved memory was **21,332,480 / 27,262,976 B**; this is a small verification workload, not model-training performance. The environment is ready for controlled experiments, but full model training was not started.

## NormWear compatibility status

The [official NormWear source](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/blob/main/main_model.py) fixes the backbone at four variables, uses one sampling rate per call, computes CWT input internally, emits per-channel 768-dimensional patch embeddings, and has no validity-mask argument. Its resampling code only resamples inputs above 256 Hz to 65 Hz; lower-rate streams are left at their supplied rate. These assumptions do not directly support the existing nine-modality multirate schema. UCI HAR has six IMU channels; BIDSleep has 3-axis accel and separate irregular HR; PPG-DaLiA/WESAD would require selecting and aligning four inputs and defining mask behavior. No fair, mask-preserving mapping was available from the current adapters, so the requested frozen representation comparison was not run; no channel or rate mapping was fabricated.

No NormWear source or checkpoint exists locally. The [official release](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha) identifies the backbone weights at **544,579,503 B**; the separate zero-shot fusion checkpoint is not needed for encoder embeddings. Local `timm` and `pytorch_pretrained_vit` packages are absent. The current `AGENTS.md` says not to compare NormWear, while this task requests it; independently, a mask-preserving four-channel/fixed-rate mapping is unresolved. No checkpoint or code was downloaded and no probe was run. See `FINAL_ARCHITECTURE.md` for the compatibility matrix and model roles.

## Event-trigger baseline and final model roles

The existing `phase-a/benchmark_policies.py` ran its 50-window PAMAP2 subject101 comparison using the local recording: continuous 50 wakeups / 449.2 KB; periodic batching 10 / 449.2 KB; simple threshold 0 / 0 KB; DSP-triggered 1 / 24.3 KB. These are simulated payload/wakeup counts for that 50-second stream, not event precision/recall or energy measurements. No ground-truth event relevance labels are available, so these results do not justify training a learned trigger yet.

The frozen architecture has exactly two deployed students: (1) the shared masked multimodal semantic encoder for activity, auxiliary sleep context, valid-reference HR, quality and supported non-clinical context; and (2) a small event send/retain/defer controller. The Phase A UCI HAR CNN remains a UCI-only teacher/benchmark, not a third deployed student. See `FINAL_ARCHITECTURE.md` for acceptance gates and the small validation-first experiment sequence.

## Remaining gate

The approved storage cleanup and native CUDA PyTorch setup are complete. The machine is ready for controlled GPU experiments, but full model training has not started. NormWear comparison remains deferred because a fair mask-preserving channel/rate mapping and local checkpoint are unavailable. Reproducible reports and scripts are preserved in this experiment bundle.
