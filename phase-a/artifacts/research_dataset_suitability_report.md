# Research Milestone Stage 1: Repository and Dataset Suitability Audit

**Audit date:** 2026-11-28  
**Scope:** Inventory existing datasets and adapters, check SensorLM assets, assess candidate datasets, and propose one shared student architecture. This report does not download data, regenerate cached windows, train models, or change the sensor schema, dataset adapters, model, DSP engine, or firmware.

## Executive decision

- Reuse the existing local UCI HAR, PAMAP2, and WESAD data, adapters, trained UCI HAR model, deterministic UCI HAR split logic, and test vectors. Do not redownload or re-extract those datasets.
- No official pretrained SensorLM checkpoint is present locally. The repository's `sensorlm/` package is a custom demonstration implementation with random initialization and synthetic data; it is not evidence of official SensorLM weights or of SensorLM distillation.
- For the next stage, prioritize BIDSleep for sleep labels. PPG-DaLiA is the cleanest additional HR regression benchmark if the existing WESAD ECG reference is not sufficient after a feasibility check. DREAMT and MIMIC-III-Ext-PPG are optional later datasets, not prerequisites for the first multitask experiment.
- Compressed archives for BIDSleep (5.9 GB) and PPG-DaLiA (2.7 GB) fit within the current D: free space of about 15.5 GiB if stored without extraction; full extracted trees do not. A BIDSleep download was attempted from the official endpoint, but after 38 seconds it transferred only about 7.5 MB (roughly 0.2 MB/s; projected completion was over eight hours). The incomplete transfer was stopped and removed. Neither new dataset is currently local. Use existing datasets while access speed/storage are unresolved; do not retry a duplicate or leave partial archives.
- Keep activity, sleep, HR regression, WESAD affect, and any future rhythm/event labels as separate tasks with dataset-specific masks and participant-level splits. Do not merge class IDs or describe WESAD stress/affect as a clinical event.

## Local inventory

| Dataset/artifact | Local state | Reuse decision |
|---|---|---|
| UCI HAR | Extracted original train/test tree and two ZIP archives under `phase-a/datasets/raw/uci_har/`; 66 files, about 0.38 GiB total. | Reuse files and existing adapter. The two archives appear redundant by name/content purpose; retain them and do not download another copy. |
| PAMAP2 | Extracted dataset with Protocol and Optional participant `.dat` files plus two ZIP archives under `phase-a/datasets/raw/pamap2/`; 22 files, about 2.90 GiB. | Reuse files and adapter. Do not fetch another archive. |
| WESAD | Extracted subject material and per-subject E4 archives under `phase-a/datasets/raw/wesad/`; 73 files, about 18.14 GiB, including 15 participant pickle files. | Reuse the existing local copy and adapter. Do not redownload or re-extract. WESAD remains its own task/domain. |
| Processed dataset cache | `phase-a/datasets/processed/` currently has no files. | Do not regenerate blindly. Reuse raw inputs and adapter path; only create versioned, split-aware cache artifacts when Stage 2 requires them. |
| Existing activity artifacts | FP32 `.keras` checkpoints, `model_int8.tflite`, reports, and the held-out firmware vectors are present. | Preserve as fixed activity baselines; do not overwrite or retrain them in Stage 1. |
| SensorLM checkpoint | No `.pt`, `.pth`, `.ckpt`, `.safetensors`, or other SensorLM weight file found. | No pretrained-teacher inference or SensorLM-distillation claim is currently supportable. |

The existing UCI HAR data pipeline materializes windows from the adapter and fits normalization from training subjects only. It has a deterministic subject split implementation and currently reports 19 train / 5 validation / 6 test participants (6,513 / 1,711 / 2,075 windows). This audit initially found no standalone manifest; Stage 2 has now created `phase-a/artifacts/participant_split_manifests.json` and `phase-a/student/create_split_manifests.py` for UCI HAR, PAMAP2, and WESAD. UCI HAR's persisted IDs were programmatically compared with the existing training split and match exactly. Overlapping windows must be generated only after assigning participants to partitions.

The project status reports the UCI HAR student at 79.52% FP32 accuracy and 0.7957 macro F1; these are the existing baseline figures, not results from the proposed multitask or distillation experiments. Keep the untouched UCI HAR test subjects as the benchmark test partition.

## Dataset suitability

| Dataset | Local/access state and useful labels | Recommended use | Limitations and separation rules |
|---|---|---|---|
| UCI HAR | Present locally. 30 participants; six fixed activity classes; waist acceleration and gyroscope at 50 Hz. UCI lists CC BY 4.0. [Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). | Primary activity task and frozen baseline. Keep the six existing class IDs and `activity_class` output. | Only six activities and one placement/domain. Preserve current subject split for comparability; never combine its class IDs with PAMAP2. Attribute the dataset in any resulting publication/artifact. |
| PAMAP2 | Present locally. Nine protocol participants with multi-placement inertial/physiology streams; current adapter uses hand/wrist temperature, acceleration and gyroscope. UCI lists CC BY 4.0. [Dataset](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring). | Separate activity generalization task or external-domain evaluation using its own label mapping. | Small participant count and different activity taxonomy, sensor placement, units, and signal rates. Existing adapter's current 2-second majority label is suitable for its existing path, not a reason to merge its labels into UCI HAR. Preserve attribution. |
| WESAD | Present locally. 15 participants (S2–S17 except S12); wrist E4 PPG/BVP, EDA, temperature and acceleration, plus chest ECG in the source pickle. The existing adapter emits wrist streams and affect labels; although it lists ECG as supported, its current window loader does not emit ECG or HR targets. The official page permits scientific, non-commercial use with attribution. [Dataset/terms](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html). | Preserve as an independent affect/stress-state task. ECG at 700 Hz could support ECG-derived HR reference labels, but beat detection and quality validation are not implemented. PPG-DaLiA remains the preferred additional reference benchmark if storage/access becomes practical. | Labels describe an experimental protocol, not a general medical event taxonomy. Do not call stress detection a clinical diagnosis. Do not redistribute the source dataset. Ensure windows from each participant stay in one partition. |
| BIDSleep 1.0.1 | Not present locally. Open ODC-By attribution database license. 47 healthy adult volunteers and 253 nights; wrist accelerometry and instantaneous HR with 30-second EEG-scored Wake/N1/N2/N3/REM/Unknown labels. Listed at 5.9 GB compressed / 27.9 GB extracted. [Dataset](https://physionet.org/content/bidsleep-dataset/1.0.1/), [license](https://physionet.org/files/bidsleep-dataset/1.0.1/LICENSE.txt). | Recommended first new dataset for sleep-stage learning. Treat nights as repeated observations nested under participant and split by participant. Preserve native timestamps and 30-second epoch alignment; exclude Unknown from supervised stage loss while retaining its mask. | It does not provide the same modality set or epoch scale as UCI HAR. The data drive lacks enough free space for a full extracted copy. |
| PPG-DaLiA | Not present locally. Public UCI dataset, CC BY 4.0. 15 participants; wrist PPG/BVP and motion sensors with chest ECG-derived HR reference; 2.7 GB compressed. [Dataset](https://archive.ics.uci.edu/dataset/495/ppg+dalia). | Preferred independent HR regression benchmark and motion robustness evaluation if WESAD-derived reference feasibility is inadequate. Use BPM regression and report MAE/RMSE/correlation by activity and quality. | Different participants/devices from WESAD; subject-level split required. Need extraction space beyond the archive. It has no sleep labels suitable for the sleep head. |
| DREAMT 2.2.0 | Not present locally. 100 participants, E4 BVP/ACC/EDA/TEMP/derived HR and technician-annotated sleep stages every 30 s; PhysioNet Restricted Health Data License and signed DUA. [Dataset/access](https://physionet.org/content/dreamt/2.2.0/). | Optional sleep-domain evaluation after access approval and storage planning. Its extra modalities are useful, but it overlaps with BIDSleep's immediate sleep role. | Restricted access; wearable and PSG folders have different leakage risks. Keep PSG-only inputs out of a wearable-only inference claim. Do not treat restricted files as openly downloadable. |
| MIMIC-III-Ext-PPG | Not present locally. Credentialed/restricted PhysioNet ICU waveform/rhythm resource; access requires account approval, training/DUA. [Dataset](https://physionet.org/content/mimic-iii-ext-ppg/1.1.0/). | Defer. Consider only as a separate offline ICU rhythm research track after authorization and a clear label/event question. | ICU distributions and label prevalence do not establish consumer wearable reliability. It is not required for the first wearable student. Never mix its label space with WESAD or present its output as diagnosis. |

### Data reuse and storage rule

The current D: drive has approximately 15.5 GiB free. Existing raw directories already occupy about 21.4 GiB, including extracted copies and archives. The two compressed new archives could fit, but full extraction cannot. The official BIDSleep endpoint was tested and was too slow for a practical full download in this run; the 7.5 MB partial was removed. Keep existing data untouched. If new data is later downloaded, fetch only the selected dataset once, verify checksums, and use direct archive processing or a storage location with adequate capacity. Do not keep duplicate extracted trees or re-download an existing dataset.

## SensorLM availability and suitability

The official Google Health SensorLM paper describes a sensor-language foundation model family trained on large paired sensor/text data. The official public repository describes reference captioning code and a SigLIP training implementation and is Apache-2.0 licensed; its README does not publish or point to pretrained checkpoint files. [Official repository README](https://github.com/Google-Health/consumer-health-research/blob/main/sensorlm/README.md), [paper](https://arxiv.org/abs/2506.09108).

The local `sensorlm/` directory is not the official repository implementation: it defines a custom PyTorch transformer with a default 5-channel, 600-sample input, 256-dimensional embeddings, a three-layer sensor encoder and four-layer text decoder. `SensorLM()` constructs randomly initialized modules; the local package includes synthetic sample generation, and no checkpoint is present. It does not match the existing UCI HAR input or demonstrate pretrained SensorLM capabilities. Therefore:

1. Do not load this local demo as a pretrained SensorLM teacher or label any results “SensorLM-distilled.”
2. Record actual official checkpoint availability as **not verified/available for this workspace** until an authorized, real checkpoint and its license/preprocessing are obtained.
3. For a transparent fallback comparison, use only task-supervised teachers trained from the existing/new permitted datasets, and label that experiment “task-teacher distillation,” not SensorLM distillation. Reuse the existing UCI HAR CNN as the activity teacher; do not invent sleep/HR/event teacher targets where no trained teacher or label exists.
4. Keep the conventional multitask student as the required direct baseline. A genuine SensorLM distillation arm remains blocked on actual checkpoint access, supported modalities, and compatible preprocessing.

## Proposed one-student architecture

Use one compact shared temporal trunk with small modality/task input adapters and small output heads:

```text
dataset-specific sensor streams + timestamps + validity/quality masks
        ↓
small modality projection / rate-aware windowing (no full per-task encoder)
        ↓
one shared depthwise-separable temporal CNN/TCN trunk
        ↓
masked temporal pooling
  ├─ activity_class head (UCI HAR six classes; PAMAP2 evaluated separately)
  ├─ sleep_stage head (Wake/N1/N2/N3/REM; native 30-second epoch)
  ├─ HR regression head (BPM only where a valid reference is available)
  └─ WESAD affect head (separate experimental label space)

existing DSP candidates + supported student outputs + confidence/quality/persistence
        ↓
separate calibrated event-trigger policy (initially deterministic)
        ↓
SUPPRESS / RETAIN_LOCALLY / TRANSMIT_EVENT / UNCERTAIN
```

Input adapters may reorder, normalize, or project the available modalities into a common small representation, while passing masks and time/rate metadata; they must not fabricate absent channels. The trunk is shared rather than cloning a feature extractor per task. Use per-task loss masks, participant-level train/validation/test splits, and balanced task sampling. Preserve native 30-second sleep epochs rather than slicing them into 2-second HAR windows. Keep class spaces and metrics in separate reports.

The event-trigger policy remains conceptually separate from task classification. Continue the DSP trigger engine as the detection baseline. WESAD experimental affect labels are not an event head. Do not add an unsupported physiological event head until a valid event dataset/label definition is selected. Calibrate confidence, persistence, hysteresis, and quality gating on validation participants only.

This architecture is a proposal, not a trained or profiled result. The currently reported MCU SRAM headroom is only 33,344 bytes and already includes a 9,460-byte arena. Do not deploy this student until PC evaluation, operator compatibility, full tensor-arena measurement, and complete firmware memory accounting demonstrate a safe margin.

## Stage 1 outcome and next step

Stage 1 audit is complete. The existing datasets and artifacts are identified for reuse; no duplicate data was downloaded or generated. Next, Stage 2 should:

1. Save a versioned participant split manifest for each task, preserving the existing UCI HAR benchmark split.
2. Validate WESAD's available ECG signal/reference path for HR feasibility before deciding whether PPG-DaLiA is necessary.
3. Select BIDSleep for the sleep task only after storage is available; do not force sleep labels into HAR windows.
4. Preserve each dataset's own labels, timestamps, rates, quality masks, license, and provenance.
5. Keep the official SensorLM distillation arm explicitly unavailable until real checkpoint access is verified; implement a clearly named supervised fallback only if the user proceeds with Stage 2/3 under that limitation.

## Sources

- [SensorLM official repository](https://github.com/Google-Health/consumer-health-research/tree/main/sensorlm)
- [SensorLM paper](https://arxiv.org/abs/2506.09108)
- [BIDSleep 1.0.1](https://physionet.org/content/bidsleep-dataset/1.0.1/)
- [BIDSleep license](https://physionet.org/files/bidsleep-dataset/1.0.1/LICENSE.txt)
- [PPG-DaLiA on UCI](https://archive.ics.uci.edu/dataset/495/ppg+dalia)
- [DREAMT 2.2.0](https://physionet.org/content/dreamt/2.2.0/)
- [MIMIC-III-Ext-PPG 1.1](https://physionet.org/content/mimic-iii-ext-ppg/1.1.0/)
