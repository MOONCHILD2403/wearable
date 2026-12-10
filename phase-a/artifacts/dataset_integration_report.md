# Dataset Integration and Validation Report

Audit date: 2026-12-07  
Scope: inspect the user-provided dataset locations, integrate bounded adapters, verify participant splits, and run adapter checks. Original dataset files were read only. No model training or distillation was run.

## Summary

| Dataset | Observed location/state | Integrity and coverage | Adapter status |
|---|---|---|---|
| BIDSleep | Extracted at `D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1`; 27.92 GiB including listing HTML | 47 participants, 253 nights, all 761 official SHA-256 entries matched; 506 CSVs / 406,175,524 rows; six non-finite numeric cells (five motion, one HR); no missing night files | Implemented: one night at a time, 30-second epoch generator; sensor samples streamed from CSV, labels from MAT |
| PPG-DaLiA | `D:\Datasets\data.zip`, 2.67 GiB; not extracted (22.48 GiB expanded) | ZIP CRC passes; 15/15 participant pickles load; all 15 nested E4 ZIPs pass CRC; no participant errors or non-finite values; HR windows align with BVP length for all participants | Implemented: one participant pickle at a time, direct ZIP read, 8-second windows with 2-second step |
| WESAD | Existing extracted project dataset, 15 participants | Existing source retained; ECG-derived HR feasibility checked on S2 smoke windows and against corrected PPG-DaLiA S1 R-peaks | Improved: chunked R-peak HR reference; ECG is excluded from wrist model input; affect labels remain a separate task |
| UCI HAR / PAMAP2 | Existing project sources | Existing participant splits preserved | Existing adapters and manifests unchanged |

## BIDSleep contents and handling

The extracted BIDSleep tree contains 47 `Bidslab*` participants and 253 numeric night directories. Each night is expected to contain `motion.csv`, `hr.csv`, and `labels.mat`; all expected files were present. The official `SHA256SUMS.txt` listed 761 entries; all 761 were checked and matched, with no missing or mismatched entries. No file was reported as corrupted.

`motion.csv` contains Unix timestamps and x/y/z accelerometry in g at irregular timestamps (median observed rate 50.13032 Hz). `hr.csv` contains timestamped instantaneous HR in bpm at an irregular median 0.2 Hz. `labels.mat` contains `expert_label`, `dreem_label`, and `recStart`. `recStart` is interpreted in `America/New_York` and aligned to the Unix timestamps. The default supervised target is the original `expert_label`; the original `dreem_label` annotation is retained in each window's metadata. Codes 0–4 map to WAKE, N1, N2, N3, REM. Code 5 is preserved as UNKNOWN with its sleep-stage target mask false. No label is synthesized when a label file is absent; the adapter records and skips nights without defensible epoch alignment.

The scan found six non-finite numeric cells across the 506 CSVs: five in motion streams and one in HR streams. These are represented as NaN with `DROPPED` quality masks by the adapter; they are not replaced by zero. This audit recorded counts by stream, not row/file offsets. No malformed/corrupt file was found by checksum or parser validation.

Expert-label epoch counts (including UNKNOWN, which remains masked from sleep-stage loss):

| Split | Participants | Nights | WAKE | N1 | N2 | N3 | REM | UNKNOWN | Total epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 30 | 155 | 14,488 | 9,017 | 50,203 | 24,344 | 34,012 | 1,749 | 133,813 |
| Validation | 8 | 45 | 3,852 | 3,106 | 13,886 | 7,068 | 10,862 | 447 | 39,221 |
| Test | 9 | 53 | 5,510 | 3,291 | 16,792 | 8,496 | 10,987 | 167 | 45,243 |
| **Total** | **47** | **253** | **23,850** | **15,414** | **80,881** | **39,908** | **55,861** | **2,363** | **218,277** |

## PPG-DaLiA contents and handling

The observed source is the original ZIP at `D:\Datasets\data.zip`, with internal root `PPG_FieldStudy`. It has 15 participant directories S1–S15 and 76 files: 15 participant pickles, 15 RespiBAN HDF5 files, 15 nested E4 archives, 30 CSVs, and one PDF. The archive itself passed CRC (`testzip` returned no bad member), as did all 15 nested E4 archives. The adapter and full audit read synchronized data from each `.pkl` directly inside the ZIP. The full extracted tree was not created, avoiding about 22.48 GiB of extra storage.

The synchronized pickle streams expose wrist BVP/PPG at 64 Hz, accelerometer at 32 Hz (stored in 1/64 g; emitted values are converted to g), EDA at 4 Hz in uS, temperature at 4 Hz in degrees C, and chest ECG at 700 Hz in native units. ECG is tagged `reference_only`; it must not be supplied as a wearable model input when evaluating wrist-only HR estimation. The available HR labels are the dataset's ECG-derived mean instantaneous HR reference in bpm, one label per 8-second window with a 2-second shift. Original sample rates, units/provenance, and target masks are preserved. HR targets outside 25–240 bpm or non-finite targets are masked, not fabricated.

Every participant's HR-label count exactly matched the number of complete 8-second windows implied by its 64 Hz BVP length. All sensor arrays and HR labels were finite in the full scan. Manifest window counts, computed participant-by-participant, are:

| Split | Participants | HR-labeled windows |
|---|---:|---:|
| Train | 10 | 44,524 |
| Validation | 2 | 8,376 |
| Test | 3 | 11,797 |
| **Total** | **15** | **64,697** |

The convenience method that returns a list can retain all windows for a participant. For bounded use, callers should use `iter_participant_windows`; it still loads one participant's compressed pickle into memory at a time because the source stores each participant as a single pickle. The full scan measured a 1.60 GiB process peak while loading participant records one by one.

## WESAD ECG-derived HR feasibility

Added a chunked 5–25 Hz ECG filter and R-peak detector, plus window-level HR calculation with plausible-range, interval-count, and signal-quality checks. The detector does not replace missing ECG values with zeros. HR targets with degraded or unavailable quality are masked from target use while the quality state and any calculable BPM remain available for audit. Wrist-only model input remains PPG, EDA, temperature, and accelerometer; ECG is used only to derive the reference target. WESAD BASELINE/STRESS/AMUSEMENT/MEDITATION labels are affect labels and are not clinical-event labels.

On the PPG-DaLiA S1 corrected R-peak reference, peak matching within 100 ms yielded 97.320% precision, 99.755% recall, and 98.522% F1. A WESAD S2 smoke pass produced plausible HR values for the first three 8-second windows (74.60, 70.94, 67.42 bpm); the first was marked VALID and the following two DEGRADED, so only the first target is mask-valid. This is a feasibility result, not clinical validation or a participant-wide accuracy study. The first-three-window S2 processing took 2.61 seconds and peaked at 1,022.7 MiB working set in the recorded process profile.

## Participant splits

The seed-42 participant manifests are created before any overlapping windows. All three splits are disjoint and their union equals the discovered participant list. Existing UCI HAR, PAMAP2, and WESAD splits were preserved exactly; the BIDSleep and PPG-DaLiA entries were added.

| Dataset | Train participants | Validation participants | Test participants |
|---|---:|---:|---:|
| UCI HAR | 19 | 5 | 6 |
| PAMAP2 | 6 | 1 | 2 |
| WESAD | 10 | 2 | 3 |
| BIDSleep | 30 | 8 | 9 |
| PPG-DaLiA | 10 | 2 | 3 |

Manifest: `phase-a/artifacts/participant_split_manifests.json`. The adapters do not generate overlapping windows across participant boundaries.

## Validation and resource measurements

- `test_dataset_integration.py`: **6/6 passed** in 21.774 seconds. Checks manifest completeness/isolation, real BIDSleep timestamp/label alignment and shapes, synthetic missing/unknown handling, actual PPG-DaLiA window shapes/rates/masks, R-peak matching, and WESAD separation of ECG reference targets from affect labels and wrist inputs.
- Existing `test_adapters.py`: **3/3 passed** in 1.956 seconds for UCI HAR, PAMAP2, and multi-rate alignment.
- Full source audit: BIDSleep checksum and chunked CSV scan took **253.98 seconds**, peak working set **174.7 MiB**. It streamed CSV reads in 200,000-row chunks; it did not materialize the dataset.
- PPG-DaLiA ZIP CRC, nested-archive CRC, and all participant-pickle checks took **184.72 seconds**, peak working set **1,600.8 MiB**. Individual pickle checks took 5.39–10.97 seconds.
- PPG-DaLiA S1 adapter smoke test successfully emitted one aligned window with shapes PPG `(512,1)`, accelerometer `(256,3)`, EDA `(32,1)`, temperature `(32,1)`, and ECG `(5600,1)`.
- BIDSleep `Bidslab00` night 1 smoke test emitted a 30-second WAKE epoch with Unix-microsecond timestamps, 3-axis accelerometry, aligned auxiliary HR, and increasing timestamps.

Peak memory is process working-set memory measured during these audit/adapter workloads; it is not a model or MCU memory measurement. Full audit processing times are local machine timings and will vary by storage device.

## Failures, limits, and next gate

- No source corruption or missing required participant file was found. Six BIDSleep sensor cells are non-finite and handled through quality masks.
- PPG-DaLiA is not extracted; access through the direct ZIP adapter works. Pickle decoding requires about 1.6 GiB peak process memory, so deployment-scale streaming would require a different source format or more memory. Do not call the list-returning convenience method on all participants at once.
- WESAD ECG HR detection remains an experimental reference generator; broader participant-level validation and HR error metrics are still needed before treating it as a trusted target. Degraded/unavailable windows are masked.
- Dataset integration is complete enough to begin dataset-specific model design, but no training/distillation has been run in this step. Keep the task label spaces separate (sleep stages, HR regression, UCI/PAMAP activity, WESAD affect). No verified pretrained SensorLM checkpoint was found in the prior audit, so do not claim SensorLM distillation.
