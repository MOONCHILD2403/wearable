# SLIP Teacher and Student Artifact Audit

Run ID: `slip_teacher_audit_20261209_01`. Seed: **42**. The audit reused existing local data, checkpoints and embeddings. It did not retrain the original CNN, alter SLIP, regenerate caches, or change existing student/deployment artifacts.

## Artifact inventory and hashes

SHA-256 values below were computed by streaming files in 8 MiB blocks. The 2.28 GB SLIP checkpoint was hashed without loading it into RAM. The full inventory with sizes and hashes is also machine-readable in [`static_audit_final.json`](static_audit_final.json). Cache shards are validated structurally/semantically; only the listed representative shard has a SHA-256 in this inventory.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `checkpoints/slip_official/model.safetensors` | 2277499076 | `8d02b61ec86d20aec08fbae5e14b2aabe7ab1bfe6bf2808b5395a8aa43f4fb99` |
| `checkpoints/slip_official/config.json` | 720 | `4f663f8dc6bb6018acae0ae35d994da9bc5c2370f874e653bad1d05ac3a805c5` |
| `checkpoints/slip_official/data_processor.py` | 3322 | `30a90988643cc959bb5f90452ce0a48bef40818d29e3277c8e49bfed580b6824` |
| `checkpoints/slip_official/modeling_slip.py` | 31386 | `8be92206861274e658bdde5e8da7866d8add87b446fa78d847f81a25770a8a10` |
| `checkpoints/slip_official/configuration_slip.py` | 1437 | `ad864014a18f1aeadecfc409660835af88724809857dd59a409786bb01195398` |
| `phase-a/student/checkpoints/tiny_1d_cnn_uci_har_fp32.keras` | 131352 | `b039fabc475c19d8b47d01375683ad92042248898d0975f1275a5b59a9c9ef2a` |
| `phase-a/student/checkpoints/tiny_1d_cnn_uci_har_best.keras` | 131562 | `df84afae137e4d3cbacc748b53f8adfd6316569faa45411d1afac4b8a83f9fb8` |
| `phase-a/student/checkpoints/slip_multitask_distilled.pt` | 567215 | `dcfbfdfae78a6be9dac73d446411c770d4bbb67096765a8ba294d7242266a084` |
| `phase-a/student/checkpoints/slip_multitask_distilled_qat.weights.h5` | 329864 | `ca2ee0fd1c2224925ddd8d012bb00c56c7517a82de5294d9a783be025312c5f7` |
| `phase-a/student/model.py` | 2843 | `cc9a6c9f9ba76e34090975dd28f8deef60746dc914e7e27d441c4b6140c31a69` |
| `phase-a/student/train.py` | 4550 | `d48da55af1ae44bd9ea2478e6ec57e931472db841b5009fc1712757bb82ab5b1` |
| `phase-a/student/dataset_pipeline.py` | 4048 | `ab73f367d5a3e2b885de60e4ebaba732634826c4be75eee9077391395be31006` |
| `phase-a/student/config.py` | 737 | `d2d7f8e4f59ba25d00eb1338c8020eba0e7e0539ce45a2d7dfc6e3875f6a142a` |
| `phase-a/student/multitask_model.py` | 2161 | `ce6769f3e03935b6f7aa7c5945ff2cd03479fc4c4f0dad39b0f0382316fd7f39` |
| `phase-a/student/train_multitask.py` | 7284 | `805a209c650770f779b6c314bc8abb83beb0e5c5b4fe1eb6ffd0da6c902f0811` |
| `phase-a/student/distillation_losses.py` | 2127 | `d4be216546d40d44c31f248de827b720c120ed8fb404c2e664f4639f2512d262` |
| `phase-a/preprocessing/uci_har_adapter.py` | 6600 | `0df8ebcb7fb79827db371925ad9ee56f30f72b666a1eebd41ea2d721d07f6a16` |
| `phase-a/preprocessing/pamap2_adapter.py` | 6949 | `d660cd374b445664ea0c616d680cf3e6dd351b4ed58833554e0cae83d139f627` |
| `phase-a/preprocessing/bidsleep_adapter.py` | 11225 | `2b862fdda2e3029c00df21c55735787d38b9cee598c256d68ab1997e7688200f` |
| `phase-a/config/sensor_schema.yaml` | 5827 | `68b4ceaac8057800bfb6fa27b6429c3f4c17a5b32a7ebda8ee47f42708042e0b` |
| `phase-a/student/slip_multitask_int8.tflite` | 90584 | `01238cc5258d5fef6546fd96429f844f52e23673118c2771c5fbd9e1711038ae` |
| `phase-a/student/model_int8.tflite` | 18568 | `48e07d4fe0ef1f708e32767349bf496e2a4c1fee058eb8557d21e8c35e8bf56a` |
| `phase-a/artifacts/student_evaluation_report.json` | 4412 | `f427afc8fdef30dd979c14c71263968a2449d3bf6b2e1e6b8ab3f58f8d64f685` |
| `phase-a/artifacts/slip_teacher_cache_report.json` | 14834 | `950b51ea45f124228132fb394ef8b039d4ce6f781479e012c36fc925f2192496` |
| `phase-a/artifacts/participant_split_manifests.json` | 6892 | `358a79b513a1dd61d2150cbbc667757cda7ee73d3796d7a3debb8a913de7a240` |
| `phase-a/artifacts/slip_multitask_quantization_evaluation.json` | 27188 | `29af62dd7174085ef0990180947c8794f0d8f9a3cdc07ccb5099e7f2b3f0df31` |
| `cache/slip_emb/extraction_run_state.json` | 138 | `1e8c4fdfe1a9ef00c4d105ab6b81715b787d04726c5e8c95ecf24d4c68be58f3` |
| `cache/slip_emb/uci_har/train/sub_01/shard_00000.npz` | 470872 | `3cfc93ad6101c386d8143cc0739d0dd83891540263a1535b964998b605b99ac2` |

## Cache and split integrity

The cache extraction manifest reports `complete`. Independent marker/shard checks found **399,716 windows / 3,173 shards**, with **0 completeness errors**; the semantic scan checked every shard and found **0 errors**.

| Dataset | Participants train/val/test | Windows train/val/test | Total |
|---|---:|---:|---:|
| uci_har | 19/5/6 | 6,513/1,711/2,075 | 10,299 |
| pamap2 | 6/1/2 | 11,546/2,744/5,300 | 19,590 |
| wesad | 10/2/3 | 56,566/11,300/18,987 | 86,853 |
| bidsleep | 30/8/9 | 133,813/39,221/45,243 | 218,277 |
| ppg_dalia | 10/2/3 | 44,524/8,376/11,797 | 64,697 |

The seed-42 participant manifest and cache participant/split assignments match exactly. All completion markers match the extraction report; shard indices are contiguous. A streaming scan found finite 640-D embeddings, `[N,10,256]` signal rows, `[N,320]` packed masks, aligned row counts and window IDs, unique IDs within each dataset, in-range task labels, and no missing task masks encoded as valid labels. UCI HAR sample IDs, labels and split membership also match the CNN input pipeline exactly in train/validation/test.

Cache metadata records dataset, participant, split, window index/ID, modality, channel order, patch size 32 and preprocessing version `aligned10x256-validmask-v1`.

## Model and preprocessing differences

| Pipeline | Input | Normalization and masks |
|---|---|---|
| Original UCI HAR CNN | 100 × 12: accelerometer XYZ, gyroscope XYZ, then six validity channels | Valid samples standardized by per-channel mean/scale fitted on train participants only; invalid values remain zero with validity channels |
| Frozen SLIP cache | 10 × 256 canonical channels: accel XYZ, gyro XYZ, PPG, EDA, temperature, HR; patch size 32 | Resampled/aligned window; each channel divided by its own mean absolute magnitude; invalid inputs use an attention mask |
| Current multitask student | 10 × 256 signal plus the 10 × 256 validity mask, concatenated to 20 Conv1D channels | Uses cached SLIP-aligned values/masks and shared encoder with task-specific heads |

The original CNN output layer is named `activity_class` and has six UCI HAR classes. UCI mapping is canonical IDs 0–5: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING. The cache uses independent UCI HAR, 18-way PAMAP2, five-way BIDSleep sleep, and masked HR targets; no label-space merging or mapping error was found. WESAD affect labels are not used as clinical event labels.

The CNN training configuration is 60 maximum epochs (50 ran; best epoch 42), batch size 128, Adam at 1e-3, class-weighted sparse cross-entropy, seed 42, early stopping on validation loss (patience 8), and validation-loss checkpoint selection. The official SLIP sensor path has 123,220,736 parameters (full unique SLIP model 401,585,793); config uses 768-D/12-layer sensor transformer, 640-D shared representation, patch size 32. The current student A/B run used eight epochs, batch size 128, AdamW at 8e-4, weight decay 1e-4, CPU, model seed 2026; the locked participant manifest is seed 42.

Quality handling: SLIP cache stores invalid sensor values separately from packed validity bits; its official processor maps invalid samples to masked patches. The student multiplies signal by validity and concatenates the validity mask. Sleep/HR losses are gated by target masks; unavailable targets are not fabricated as zeros.

## Existing performance and gap hypotheses

The original CNN was re-evaluated using its original participant split and preprocessing. Reproduced validation: accuracy 0.9252, macro-F1 0.9228; test: accuracy 0.7952, macro-F1 0.7957. This exactly matches the saved reference; test IDs: 2,075.

Original CNN: 7,302 parameters. Current multitask student: 139,774 source parameters; 57,214 parameters remain in the INT8 deployed graph. Same-window quantization metrics: UCI HAR FP32/INT8 accuracy 0.5147/0.5181; PAMAP2 0.1891/0.1949; sleep 0.3778/0.3779; PPG-DaLiA HR MAE 9.52/9.50 bpm.

Potential causes are not mutually exclusive: a 100-point, globally standardized UCI CNN input is different from the 256-point, per-window magnitude-normalized shared student input; the shared encoder has 20 input channels and learns heterogeneous tasks; and the existing 8-epoch CPU student runs had weak UCI/PAMAP results. No single-task controlled ablation exists, so shared-encoder interference is not established. Frozen SLIP probes also show useful activity information, which argues against a label/cache failure as the sole cause.

## Detailed evaluation data

See [`cnn_teacher_evaluation.json`](cnn_teacher_evaluation.json), [`teacher_linear_probe_metrics.json`](teacher_linear_probe_metrics.json), and [`frozen_slip_mlp_pilot_metrics.json`](frozen_slip_mlp_pilot_metrics.json) for full per-class and per-participant metrics, confusion matrices, splits, sample counts, training history and elapsed times. [`supplemental_artifact_hashes.json`](supplemental_artifact_hashes.json) hashes the remaining baseline reports, INT8 header and evaluation scripts.
