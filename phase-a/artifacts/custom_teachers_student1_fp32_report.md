# Custom Teachers → FP32 Student 1 Report

Run: `phase-a/experiments/custom_teachers_student_20261210_01/` (2026-12-10).

## Outcome

Validation selected **A_supervised** at epoch 14 (score 0.5128); the matched distilled model scored 0.5082. Selection was locked before opening the held-out test labels. The selected FP32 checkpoint is `student1_selected_fp32.pt` (SHA-256 `4b5a7a4a38148a38640c2874eedff28b0e1feee6d5a7b62ad65198f9780d1dc9`).

All four teachers were trained from random initialization. These are custom task specialists and SensorLM-inspired targets; no pretrained SensorLM weights or logits were used. WESAD outputs describe its dataset-defined affect labels, not clinical events.

## Data and split isolation

All existing participant-level manifests were preserved. BIDSleep was restricted to the approved subset: train Bidslab06/13/18/30/50/55, validation Bidslab11/14, test Bidslab07/56. Other dataset participants were unchanged. No participant crosses splits. Existing preprocessed cache windows and validity masks were used; only valid labeled windows entered task losses. PPG-DaLiA and BIDSleep were consumed from existing local cache/source paths; no dataset was copied or regenerated.

Teacher outputs and hierarchy targets used for student training were cached only for train participants. Validation outputs were used for model selection; test teacher outputs/labels were read only after the A/B selection was locked. Train-only normalization/scaling was preserved. Target shards store the sample IDs, participant IDs, split labels and hashes.

## Selected teacher validation results

| Teacher | Selected epoch | Validation metrics |
|---|---:|---|
| activity | 20 | UCI acc 0.9205, macro-F1 0.9223; PAMAP2 acc 0.6731, macro-F1 0.4483 |
| sleep | 6 | acc 0.3291, macro-F1 0.1974 |
| hr | 7 | MAE 7.7890 bpm, RMSE 11.6396 bpm |
| wesad | 6 | acc 0.5791, macro-F1 0.4935 |

## Held-out test results

Each row uses exactly the same sample IDs for the teacher and both students. [`heldout_test_evaluation.json`](../experiments/custom_teachers_student_20261210_01/heldout_test_evaluation.json) stores every test sample ID and its SHA-256, plus full confusion matrices, per-class precision/recall/F1 and support.

| Task | N | Custom teacher | A supervised | B distilled | Train-only majority/mean baseline |
|---|---:|---|---|---|---|
| activity_uci | 2075 | acc 0.7263, macro-F1 0.7509 | acc 0.6583, macro-F1 0.6894 | acc 0.6713, macro-F1 0.6998 | acc 0.1904, macro-F1 0.0533 |
| activity_pamap | 5300 | acc 0.4425, macro-F1 0.2900 | acc 0.3808, macro-F1 0.2471 | acc 0.4326, macro-F1 0.2764 | acc 0.1174, macro-F1 0.0117 |
| sleep | 10188 | acc 0.3004, macro-F1 0.1952 | acc 0.3036, macro-F1 0.2000 | acc 0.3390, macro-F1 0.1738 | acc 0.3634, macro-F1 0.0888 |
| hr | 11797 | MAE 6.5465, RMSE 10.1794 bpm | MAE 12.1259, RMSE 16.4201 bpm | MAE 12.5248, RMSE 17.2005 bpm | MAE 18.2057, RMSE 23.7202 bpm |
| wesad | 9062 | acc 0.4958, macro-F1 0.4539 | acc 0.4656, macro-F1 0.4017 | acc 0.4734, macro-F1 0.4193 | acc 0.3889, macro-F1 0.1400 |

## Per-class and error analysis

The JSON report contains class-wise precision, recall, F1, support, and confusion matrices for all classification tasks and all three learned models. Key limitations:

- UCI HAR Student A reaches 0.658 accuracy / 0.689 macro-F1; B is 0.671 / 0.700. Both trail the specialist teacher (0.726 / 0.751) and miss the development target near 0.79.
- PAMAP2 remains weak (A 0.247, B 0.276 macro-F1); B is below teacher macro-F1 0.290. Several classes have no held-out support under the preserved split; their zero-support rows are not evidence of class performance.
- Sleep is weak and imbalanced. A macro-F1 is 0.200, B 0.174, teacher 0.195. Student accuracies (0.304/0.339) are below train-majority accuracy (0.363), though macro-F1 exceeds the majority baseline. The UNKNOWN label has zero test support.
- HR shows negative transfer: A MAE 12.13 bpm and B 12.52 bpm versus teacher 6.55 bpm. Both beat the train-mean baseline (18.21 bpm MAE) but miss the <10 bpm development target.
- WESAD affect remains modest: A macro-F1 0.402, B 0.419, teacher 0.454. B improves over A but remains below the teacher; this is affect classification, not clinical-event detection.
- B is better than A on test UCI HAR, PAMAP2 and WESAD, but worse on sleep macro-F1 and HR MAE. It was not selected because validation-only score favored A; test differences were not used to change selection.

Both students outperform the train-only majority/mean baseline in macro-F1 or HR error on the test evaluation, but the results do **not** establish a strong general-purpose wearable model. The largest remaining issues are cross-task negative transfer, low PAMAP2/sleep performance, and HR degradation.

## Model and resource record

| Model | Parameters | Best FP32 checkpoint bytes | Training time | Peak process RSS | Peak CUDA allocated / reserved |
|---|---:|---:|---:|---:|---:|
| A_supervised | 59,953 | 261,573 | 19.1 min | 1.38 GiB | 42.9 / 72.0 MiB |
| B_custom_distilled | 59,953 | 261,573 | 25.6 min | 1.52 GiB | 43.2 / 74.0 MiB |

Student 1 uses a 32-D latent; the saved selected model contains 59,953 floating-point parameters and its selected artifact is 260,749 bytes. Specialist teachers contain 44,353–45,848 parameters each. Total teacher training compute was 31.7 minutes. The run used batch size 64, five task-balanced training streams, class-weighted classification losses, validation early stopping, and saved epoch/best/last checkpoints.

Reproducible prediction entry point: [`infer_student1.py`](../experiments/custom_teachers_student_20261210_01/infer_student1.py). Input must be preprocessed float32 `[N,10,256]` windows plus boolean validity masks `[N,10,256]`; the script returns all task heads and per-channel quality predictions. Full training settings, per-epoch metrics, checkpoints, target-cache manifest, and logs are preserved in the run folder.

No quantization, QAT, TFLite, firmware, Renode, Student 2, physical latency, or energy evaluation was performed in this phase.
