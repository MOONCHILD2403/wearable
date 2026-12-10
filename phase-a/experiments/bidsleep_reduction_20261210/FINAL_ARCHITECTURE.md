# Final Two-Student Architecture Decision

## Deployed models

| Student | Responsibility | Inputs | Outputs | Current starting point |
|---|---|---|---|---|
| 1. Multimodal semantic encoder | Encode schema-compliant sensor windows, quality/missingness and context; provide compact latent features | The existing nine-modality schema with per-channel validity/quality masks and native-rate alignment | Latent vector; activity, auxiliary sleep-context, HR regression where reference is valid, signal quality, and supported non-clinical context outputs | Existing shared lightweight temporal CNN/TCN in `phase-a/student/multitask_model.py`; existing 139,774-parameter multitask checkpoint stays a research baseline |
| 2. Event trigger | Decide whether an encoded candidate is sent, retained locally, or deferred/accumulated under buffer and communication constraints | Student 1 latent, confidence, quality, DSP event context, buffer state and explicit resource costs | `SEND`, `RETAIN`, optional `DEFER` | Existing DSP trigger engine and bounded event/transport simulator are the baseline; begin with a compact policy/MLP only after decision targets are specified |

There are exactly two deployed students. The original six-class UCI HAR CNN remains a teacher and benchmark; it is not an additional deployed student. SLIP and any future compatible teacher are training-only.

## Teacher and target roles

- **Frozen SLIP:** Reuse the existing 399,716-row, 640-dimensional cache; do not regenerate it. It supplies representation targets only. Keep dataset label spaces and masks separate.
- **Original UCI HAR CNN:** UCI HAR activity teacher only, aligned by the exact cached sample IDs. It must not supervise PAMAP2, BIDSleep, WESAD or HR.
- **NormWear:** Its official `main_model.py` fixes the backbone to `nvar=4`, accepts `[B,C,T]` with one sampling rate per call, internally computes CWT features, and returns `[B,C,P,768]` embeddings. Its `get_embedding` function only resamples rates above 256 Hz to 65 Hz; it does not accept a validity mask. Thus it is not a direct fit for this project's nine-modality/multirate/masked interface. UCI HAR's six IMU channels and BIDSleep's three-axis accel plus separate irregular HR do not match four same-rate channels as-is. PPG-DaLiA/WESAD have broad PPG/ECG/GSR/IMU overlap but would need channel selection, alignment and an explicit missingness policy. The local checkout has no NormWear source or checkpoint; the official backbone checkpoint is 544,579,503 B, and local `timm` / `pytorch_pretrained_vit` dependencies are absent. The current AGENTS.md guardrail says not to compare NormWear; no checkpoint was downloaded and no NormWear probe was run. The task-requested comparison remains pending resolution of that guardrail and compatibility policy.

| Local dataset | Broad NormWear modality overlap | Compatibility blocker before use |
|---|---|---|
| UCI HAR | Acceleration/gyroscope → IMU | Six channels exceed the local model's four-channel constructor; axis order, units, resampling, CWT and normalization need an explicit verified adapter. |
| PAMAP2 | Multiple body-worn IMUs | More sensor channels/placements than four; choosing channels and handling body position must be justified before use. |
| WESAD | Wrist BVP/PPG, ECG, EDA/GSR, accelerometer/IMU | Broad overlap, but multiple rates (4–700 Hz), body locations and missing masks are not handled by the single-rate API. Affect labels stay separate. |
| PPG-DaLiA | BVP/PPG, ECG reference, EDA/GSR, accelerometer/IMU | Could select four channels, but streams have distinct rates; ECG must remain reference-only; no mask API or verified preprocessing map. |
| BIDSleep | Apple Watch accelerometry/IMU | Three axes plus separate ~0.2 Hz irregular HR do not fit the four-channel same-rate interface; no valid direct mapping found. |
- **DSP/statistical targets:** Use documented motion/signal-quality statistics and existing DSP candidates as structural targets. They are not clinical event labels.
- **Sleep and HR:** Sleep is an auxiliary task, not the primary research objective. HR targets require valid source reference and masks; WESAD affect labels and elevated HR are not diagnoses.

## Event-trigger evaluation baseline

The existing Python `EventDrivenSensingEngine` evaluates the six DSP rules (acceleration magnitude, motion variance, gyro magnitude, PPG quality, HR deviation, EDA change), merges/cools down events, captures a 5-second pre/2-second post context, and enqueues bounded payloads. Existing transmission simulations compare continuous, periodic, simple threshold and DSP-triggered policies. Treat the DSP policy as the baseline. A learned Student 2 needs non-clinical candidate relevance/cost targets and held-out replay scenarios; do not train it against invented medical labels or infer physical energy from the simulator.

## Smallest defensible experiment sequence

1. Keep current checkpoints/caches and subject-level manifests immutable. Audit the existing results; original CNN cached logits are usable for UCI HAR only.
2. Resolve NormWear's checkpoint/source and exact preprocessing before any use. Until then, test the existing semantic student with isolated task heads/ablation on existing embeddings and labels; keep frozen SLIP as the only representation teacher.
3. Run one validation-selected UCI-only CNN-KD pilot against the current UCI supervised/distilled baseline, then evaluate its held-out participants once if validation improves. Use the exact cached sample IDs, ground-truth CE plus temperature-scaled KL, and retain the teacher only if the student gains on accuracy and macro-F1 without harming other tasks.
4. Test sleep only on the reduced participant-independent subset after its data/link integrity check. Report it as an auxiliary task and do not merge its labels with other datasets.
5. Before training Student 2, define a transparent event/cost target from DSP candidate replay and buffer/transport constraints. Compare a tiny policy/MLP to the unchanged DSP baseline on participant-held-out and deterministic stress scenarios. Require event recall/precision, false sends, missed candidates and bytes; simulated energy/latency stays labeled as simulation.
6. Quantize/deploy only the selected Student 1 model after validation, with existing firmware/deployment artifacts frozen until a separately reviewed export.

## Stop criteria

No large training, encoder adaptation, cache regeneration, deployment change or cloud transfer is authorized by this architecture note. If NormWear inputs cannot be mapped without unsupported resampling or normalization assumptions, omit it and document incompatibility. Stop any storage reduction at the deletion-approval gate documented in `BIDSLEEP_STORAGE_REPORT.md`.
