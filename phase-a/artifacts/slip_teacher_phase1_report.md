# SLIP Teacher: Phase 1 Inspection and One-Window Smoke Test

Date: 2026-12-07  
Scope: repository and official checkpoint inspection, then one real training-participant UCI HAR window through the official SLIP sensor embedding path. No dataset adapter, split manifest, baseline model, or deployment artifact was changed. No full-dataset embedding run or training was started.

## Decision

**GO for Phase 2 sensor-only teacher embeddings, after user approval.** The downloaded official sensor encoder, pooler, and projection loaded strictly and produced a finite, deterministic 640-dimensional representation for a real UCI HAR training window on CPU. Keep extraction on the sensor-only path and set custom attention dropout to zero during evaluation.

**NO-GO for Gemma text generation / full multimodal model loading in this environment.** The official remote model class attempts to fetch `google/gemma-3-270m` configuration during construction and receives HTTP 401 because this environment has no access to that gated repository. The sensor embedding method does not require or invoke Gemma, so this does not block the planned frozen embedding teacher. Do not proceed to Phase 2 until the user approves this Phase 1 result.

## Repository inspection

| Concern | Existing location and finding |
|---|---|
| Sensor schema and quality codes | `phase-a/config/sensor_schema.yaml`; six quality states and a nine-modality device schema |
| Dataset adapters | `phase-a/preprocessing/`: UCI HAR, PAMAP2, WESAD, BIDSleep, and PPG-DaLiA adapters |
| Participant splits | `phase-a/artifacts/participant_split_manifests.json`; deterministic seed 42, participant-level splits made before windows. UCI HAR 19/5/6, PAMAP2 6/1/2, WESAD 10/2/3, BIDSleep 30/8/9, PPG-DaLiA 10/2/3. The smoke input is from UCI HAR train subject `sub_01`. |
| Existing student | `phase-a/student/model.py` and `dataset_pipeline.py` implement the small UCI HAR activity CNN and mask-aware normalization. No Sleep or HR multitask heads are present in `phase-a/student/`; do not describe the current student as a multitask model. |
| Local model artifacts | FP32/INT8 UCI HAR checkpoints and TFLite exports are under `phase-a/student/`; none were modified. |

## Official SLIP architecture, checkpoint, and license

The downloaded files are in `D:\web projects\wearable\checkpoints\slip_official`, from `leochen085/SLIP` revision `327fd7e9f34f6dbcdb79481b5a680fabf92d3795`. `model.safetensors` is **2,277,499,076 bytes** and all 501 stored tensor entries are FP32. The Hugging Face model card and repository declare MIT; see the [official model card](https://huggingface.co/leochen085/SLIP) and [official SLIP repository](https://github.com/yuc0805/SLIP).

The downloaded `config.json` specifies a 768-dimensional, 12-layer, 12-head sensor Transformer; FlexMLP patch embedding; 65 attention-pooling queries (one CLS plus 64 caption queries); and a 640-dimensional sensor projection. The full text path is a Gemma-3-270M-derived model split at layer 12, with six decoder layers augmented by cross-attention. In the pinned code snapshot, the FlexMLP module's base patch is 32 (the learned patch projection has 96 inputs = 3 × 32); runtime patches can be resized by interpolation. SLIP's processor left-pads to a patch multiple, produces per-sample normalized values (`x / mean(abs(x))`), a validity mask, and normalized time indices. Missing NaNs are masked and zero-padded only after the mask is recorded.

### Parameter count reconciliation

The safetensors file stores **569,357,953 FP32 tensor elements**. It stores the Gemma vocabulary embedding and output-head tensors separately even though their shapes and bytes are identical. The two `[262144, 640]` tensors were verified byte-for-byte equal; removing that one 167,772,160-element tied duplicate gives **401,585,793 unique parameters** (about 402M):

| Component | Unique parameter count |
|---|---:|
| Sensor encoder | 116,044,800 |
| Gemma branch plus its added cross-attention | 277,955,456 |
| Attention pooler | 6,724,736 |
| Pooling queries | 41,600 |
| Sensor projection | 409,600 |
| Text projection and temperature | 409,601 |
| **Total unique** | **401,585,793** |

The unique parameter payload is **1,606,343,172 bytes in FP32** or **803,171,586 bytes in FP16** (parameter storage only; excludes activations and runtime overhead). The isolated sensor path loaded for this smoke has **123,220,736 parameters**, about 493 MB FP32 or 246 MB FP16. These are weight-size calculations, not measured GPU memory. The card currently also says “~220M parameters”; that number conflicts with its listed 120M sensor encoder plus Gemma-3-270M-derived branch and with the checkpoint tensor inventory. The checkpoint-derived, tied-weight-deduplicated count above is based on the downloaded file.

The official `SLIPModel.get_sensor_embedding` implementation calls `embed_sensor`, the sensor encoder/pooler, and `img_to_latents`; it does not call the Gemma text or decoder forward. The smoke harness instantiates those exact official classes and invokes that official method. It strictly loads all 196 required keys from the downloaded checkpoint. Missing and unexpected component keys are both empty. The remaining 305 full-model checkpoint keys are recorded by name in `slip_teacher_smoke.json`; they belong to the unused text/decoder and contrastive branches and were not initialized or used by the sensor-only path.

The full `SLIPModel` class itself could not be instantiated: its constructor calls `AutoConfig.from_pretrained("google/gemma-3-270m")`, which returned 401. Sensor-only component isolation avoided that dependency without modifying the downloaded official source or substituting weights.

## Modality compatibility audit

The official paper describes a 618,508-pair pretraining mixture from UTSD, NormWear, Capture-24, and synthetic ChatTS samples across health, web, nature, energy, IoT, environment, and transport domains. Its released pretraining description does **not** publish a per-modality count or exhaustive channel inventory. Therefore, modalities listed as “demonstrated” below refer to the paper's downstream evaluation/transfer inputs, not a claim that every modality had a known pretraining frequency. The official paper's [dataset table](https://arxiv.org/html/2603.11950) documents UCI-HAR ACC/GYRO, PPG datasets, SleepEDF EEG, PTB-XL ECG, and multimodal WESAD; the [SLIP dataset card](https://huggingface.co/datasets/leochen085/SlipDataset) describes the pretraining corpus sources.

| Local dataset | Local sensor inputs in this project | Official SLIP evidence and assessment |
|---|---|---|
| UCI HAR | Waist accelerometer + gyroscope, six axes at 50 Hz | Exact ACC/GYRO configuration is an official downstream evaluation input; best-supported direct match. One real window passed. |
| PAMAP2 | Accelerometer, gyroscope, temperature; 100 Hz | ACC/GYRO are demonstrated in UCI-HAR evaluation and temperature appears in the multimodal WESAD evaluation inputs. Sensor placement, units, rate, and channel count differ; FlexMLP supports variable channels and patch sizes. |
| WESAD | Wrist ACC 32 Hz, BVP/PPG 64 Hz, EDA 4 Hz, temperature 4 Hz; chest ECG reference 700 Hz | Official downstream WESAD evaluation lists chest ACC/ECG/EMG/EDA/temperature/respiration and wrist ACC/BVP/EDA. Do not conflate this downstream exposure with confirmed pretraining modality counts. |
| PPG-DaLiA | Wrist PPG/BVP 64 Hz, accelerometer 32 Hz, EDA/temperature 4 Hz; chest ECG 700 Hz reference; HR labels per 8 s window / 2 s step | PPG and ECG are represented in official PPG/ECG downstream evaluations; ACC, EDA, and temperature appear in WESAD downstream inputs. Rate and sensor placement differ. Keep ECG reference-only for wrist HR tasks. |
| BIDSleep | Apple Watch accelerometry irregular ~50 Hz plus irregular IHR ~0.2 Hz; expert/Dreem 30 s sleep-stage labels | Local BIDSleep inputs contain no raw EEG, EOG, or EMG. SLIP has a downstream SleepEDF evaluation using two EEG channels, so EEG has transfer evidence; the BIDSleep wrist ACC/HR configuration remains different. EOG is not documented in the inspected SLIP modality tables. |

This matrix is a compatibility audit, not a claim that SLIP natively understands channel names or measurement units. SLIP processes each channel as a generic time series and applies per-sample magnitude normalization. The official training corpus's exact per-channel modality coverage remains undisclosed in the inspected sources.

## Local smoke test

| Measurement | Result |
|---|---|
| Checkpoint path | `D:\web projects\wearable\checkpoints\slip_official\model.safetensors` |
| `.gitignore` | Root `.gitignore` contains `/checkpoints/slip_official/` and `/cache/slip_emb/`. This workspace has no `.git` metadata, so `git check-ignore` could not verify the index; the ignore rule is present. |
| Runtime | PyTorch `2.11.0+cpu`; CUDA unavailable (`torch.version.cuda=None`, `torch.cuda.is_available()=False`); CPU FP32 fallback used. No GPU or FP16 execution was measured. |
| Real input | UCI HAR train `sub_01`, `uci_har_sub_01_w00000`, label STANDING; shape `[1,6,100]`, 600/600 values valid; channel order accel XYZ then gyro XYZ; 50 Hz. |
| Patchify | Runtime patch size 32; left padding expands length 100 to 128, yielding four `[32]` patches per channel. |
| State load | 196/196 sensor path tensor keys loaded with `strict=True`; missing `[]`, unexpected `[]`; model frozen and `eval()`; no unused random sensor parameters. |
| Output | `[1,640]`, `torch.float32`, all finite. |
| Determinism | Two calls match with `atol=1e-6`, `rtol=0`. The official attention implementation passes fixed nonzero `dropout_p` directly to PyTorch SDPA, which remains stochastic in `eval()`. The smoke wrapper sets the 13 sensor/pooler attention dropout probabilities to 0 for evaluation; no weights or downloaded source files were altered. |
| Latency | 0.067410 seconds for one warmed-up CPU FP32 window. This is a local CPU measurement, not GPU performance. |
| Peak RAM | Process peak working set **1,375,186,944 bytes** (about 1.28 GiB), up **1,111,732,224 bytes** from its starting RSS. System available memory changed from **5,003,444,224** to **4,514,566,144 bytes** during the run (a 488,943,616-byte decline; endpoint delta, not a system peak attribution). |
| Peak VRAM | 0 bytes measured; CUDA was unavailable. |
| Load time | 9.4466 seconds for the isolated sensor path and checkpoint component weights. |

The JSON record includes the complete list of unused full-checkpoint keys and the tied-weight hash: [`slip_teacher_smoke.json`](slip_teacher_smoke.json). Re-run one sample with `python phase-a/student/slip_teacher_smoke.py` (disable progress bars with `TQDM_DISABLE=1` and `HF_HUB_DISABLE_PROGRESS_BARS=1`).

## Runtime caveats and remaining gate

- The actual host runtime is CPU-only despite the expected GTX 1650; install and verify a compatible CUDA PyTorch build before claiming or measuring GPU FP16 performance.
- Full Gemma-backed construction needs access to the gated Gemma config and returned 401. The sensor-only path required for feature distillation works without it; text decoding was not tested.
- `torchvision 0.23.0` was preinstalled but incompatible with `torch 2.11.0`, causing Transformers to fail before model construction. It was uninstalled so the sensor-only path could import. Pip also reported the pre-existing `torchaudio 2.8.0` / `torch 2.11.0` version mismatch; torchaudio is unused by this smoke.
- Do not start adapter changes, cache extraction, training, or baseline comparison in this phase. Phase 2 remains pending user approval of this report. Before a full extraction, keep task splits isolated and confirm the per-dataset preprocessing and quality-mask mapping against the official sensor input contract.
