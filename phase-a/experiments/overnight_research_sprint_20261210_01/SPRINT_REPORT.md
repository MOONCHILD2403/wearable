# Overnight Research Sprint Report

Run: `overnight_research_sprint_20261210_01` (2026-12-10)

## NormWear compatibility and checkpoint audit

Audited the official [NormWear source](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear), [release](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha), [model card](https://huggingface.co/mosaic-laboratory/normwear), and [paper](https://arxiv.org/html/2412.09758v2). The paper describes 65 Hz, six-second pretraining segments, linear detrending, and Gaussian smoothing (sigma 1.3). The official example and local smoke accept three real channels; the backbone returns 768-D patch embeddings. A six-second input was not forced onto the existing two-second window IDs, so these results are a small compatibility probe, not a reproduction of the paper's pretraining/downstream protocol.

The official release checkpoint is 544,579,503 bytes; SHA-256 `36d0bca18356ccfc8e8916058bf838f26f1212a646f5780b487ad78581a92561`. All 261 backbone tensors load with `strict=True`; parameter count is 136,112,328. The released state dict is bare, while the wrapper's optional loader expects a nested `model` key and catches failures silently. Calling that loader with the release file left random weights. The smoke test was corrected to load the bare state dict strictly before inference; output shape `[1,3,183,768]` was finite. GTX 1650 peak allocation/reservation in that smoke was 576,585,728 / 637,534,208 bytes. Probe loading is explicitly strict.

## Frozen probe comparison

Compared existing held-out participant windows by exact `window_id`. Each participant contributed at most four evenly spaced windows per class. NormWear received only three actual accelerometer axes, and only when all values were finite and marked valid. WESAD native 32 Hz and PAMAP2 native 100 Hz data were resampled to 65 Hz, detrended, and smoothed. No imputation, fake channels, or HR-as-PPG substitution occurred. Existing SLIP embeddings were read without modification. SLIP's cached inputs use the broader project signal/mask stream, so identical sample IDs do **not** mean identical modality inputs.

| Dataset / target | Held-out windows | NormWear accuracy / macro-F1 | SLIP accuracy / macro-F1 | NormWear selected epoch / SLIP |
|---|---:|---:|---:|---:|
| WESAD affect (four non-clinical states) | 48 | 0.3125 / 0.2841 | 0.2500 / 0.2458 | 4 / 13 |
| PAMAP2 activity (native 18-class mapping) | 96 | 0.2188 / 0.1054 | 0.2604 / 0.1692 | 1 / 2 |

The sample is small and class-balanced within the per-participant cap; class-level precision, recall, support and confusion matrices are in `metrics.json`. Do not interpret these scores as a model selection result. NormWear's WESAD weights are described as pretraining-unseen in the paper, although that paper reports a WESAD downstream evaluation. PAMAP2 does not appear in its published pretraining table, which is not independent proof of no overlap. PPG-DaLiA appears in that table and was excluded from comparison. SLIP's exact pretraining overlap with these datasets was not established in this sprint.

**Teacher recommendation:** keep SLIP as the project baseline; do not replace it on these small modality-mismatched probes. NormWear is a bounded WESAD research candidate, while the current sample favors SLIP on PAMAP2. A larger comparison would need to retain the locked participant splits, validate the same real input channels for both teachers, and establish pretraining overlap before interpreting generalization.

## Data integrity and resources

- Existing five-dataset cache audit remains clean: 3,173 shards / 399,716 windows, finite embeddings, aligned metadata, labels in range, quality masks present, unique sample IDs, and no recorded errors. No cache was rebuilt.
- Locked train/validation/test participant manifests were reused. WESAD feature counts are 160/32/48; PAMAP2 counts are 214/48/96. Feature-shard assertions confirmed participant/split assignments, unique IDs across partitions, finite aligned arrays, and matching NormWear/SLIP held-out ID hashes. See `integrity_checks.json`.
- First-pass participant streaming and feature extraction took 181.63 seconds; cached rerun took 0.02 seconds. First-pass peak GPU allocation/reservation was 598,405,632 / 673,185,792 bytes. Maximum process working set observed in sampled snapshots was 2,280,771,584 bytes; this is sampled, not a guaranteed process peak. The validation heads took 0.08–0.22 seconds each in the cached run. No full student model was trained.
- PPG-DaLiA was inspected for overlap and is excluded because it is named in NormWear pretraining. WESAD's affect labels remain affect labels, not clinical events. BIDSleep was not probed because its adapter/timebase and quality-mask alignment to this 65 Hz accelerometer-only input were not validated during this bounded sprint.

## Student designs and decision

**Student 1 — semantic temporal student:** keep the current schema's explicit value and validity channels. Use a mask-aware, axis-grouped depthwise temporal stem followed by a compact dilated TCN and a 128-D shared latent with INT8-friendly operations. Keep independent activity heads for UCI HAR and PAMAP2, a separate five-stage BIDSleep head, and a masked HR regression head; never merge label spaces. Use supervised losses only where target masks are true. Distill representations from a verified frozen teacher, and reserve UCI CNN soft-logit distillation for UCI HAR. Select by validation macro-F1/MAE and report per-task performance. The existing 7,302-parameter specialist UCI CNN remains the current benchmark (79.52% / 0.7957 test accuracy/macro-F1); the historic shared student reached 48.10% / 0.3969 with SLIP KD. Those runs have materially different input pathways from the specialist CNN. No causal single-task ablation exists, so shared-encoder interference is a hypothesis, not a finding.

**Student 2 — event policy:** retain the existing DSP trigger engine as the baseline. On its existing 50-second PAMAP2 subject101 replay, continuous policy produced 50 wakeups / 449.2 KB, batch-5 10 / 449.2 KB, threshold policy 0 / 0 KB, and DSP 1 / 24.3 KB (94.6% payload and 98.0% radio-wakeup savings versus continuous). These are simulator outputs, not measured physical transmission energy. There are no ground-truth event labels in the replay, so event precision/recall, false sends and misses are unavailable; zero threshold sends are not a successful detector. A learned MLP is not justified until non-clinical candidate relevance and costs are labeled and held-out replay can score misses and false sends.

## Failures and limits

The first smoke test was insufficient because the official wrapper silently swallowed its checkpoint-format mismatch; it was replaced with a strict-load smoke test. Initial probe attempts also exposed the wrapper's CPU NumPy conversion and non-contiguous input assumptions; the extraction path now supplies contiguous CPU arrays and uses CUDA only for the encoder. No probe results were taken from random weights. PPG-DaLiA comparison was deliberately omitted for pretraining overlap. No full training, NormWear2, dataset duplication, cache regeneration, firmware change, QAT change, physical latency, or energy measurement was performed.

## Reproduction artifacts

- Config and scripts: `probe_config.json`, `run_normwear_probes.py`, `validate_probe_artifacts.py`, `normwear_smoke.py`.
- Metrics and integrity: `metrics.json`, `integrity_checks.json`.
- Frozen feature shards and per-epoch probe checkpoints: `cache/normwear_features/` and `probe_checkpoints/`.
- Official source and checkpoint: `NormWear_source/` and `checkpoints/normwear_pretrain_ckpt.pth`.
- Logs: `probe_run.log`, `normwear_smoke.log`, `checkpoint_compat.log`, `integrity_validation.log`.
