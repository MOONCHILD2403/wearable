# SLIP Distillation Controlled Evaluation

Same held-out participant test shards were used for both variants. Activity label spaces remain dataset-specific; WESAD affect labels are excluded from clinical/event tasks.

## Supervised

- Parameters: 139,774
- FP32 checkpoint file: 567,242 bytes
- Dynamic INT8 Linear export: 278,201 bytes (PyTorch dynamic INT8 for Linear layers; Conv1d/GroupNorm remain FP32)
- Single-window CPU latency: 0.5650 ms

- Activity (uci_har): accuracy 0.2742; macro-F1 0.1752; n=2,075
- Activity (pamap2): accuracy 0.2070; macro-F1 0.0854; n=5,300
- Sleep: accuracy 0.3725; macro-F1 0.1089; n=45,076
- HR (ppg_dalia): MAE 11.354 bpm; RMSE 16.414 bpm; n=11,797

## Distilled

- Parameters: 139,774
- FP32 checkpoint file: 567,215 bytes
- Dynamic INT8 Linear export: 278,162 bytes (PyTorch dynamic INT8 for Linear layers; Conv1d/GroupNorm remain FP32)
- Single-window CPU latency: 0.6037 ms

- Activity (uci_har): accuracy 0.4810; macro-F1 0.3969; n=2,075
- Activity (pamap2): accuracy 0.1506; macro-F1 0.0848; n=5,300
- Sleep: accuracy 0.3770; macro-F1 0.1491; n=45,076
- HR (ppg_dalia): MAE 9.483 bpm; RMSE 13.913 bpm; n=11,797

Teacher sensor-path parameters: 123,220,736; complete teacher unique parameters: 401,585,793.
Teacher extraction: 21.21 hours; peak working set 2,327,412,736 bytes.
Student training: supervised 606.76s; distilled 540.74s.
Overall peak process working set: 2,327,412,736 bytes.
Quantized export is dynamic INT8 for Linear layers only; convolution and normalization parameters remain FP32.

## Cached windows by split

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| uci_har | 6,513 | 1,711 | 2,075 |
| pamap2 | 11,546 | 2,744 | 5,300 |
| wesad | 56,566 | 11,300 | 18,987 |
| bidsleep | 133,813 | 39,221 | 45,243 |
| ppg_dalia | 44,524 | 8,376 | 11,797 |

## HR target availability

| Dataset | Split | Windows | Valid targets | Finite but quality-masked | Missing/implausible |
|---|---|---:|---:|---:|---:|
| ppg_dalia | train | 44,524 | 44,524 | 0 | 0 |
| ppg_dalia | validation | 8,376 | 8,376 | 0 | 0 |
| ppg_dalia | test | 11,797 | 11,797 | 0 | 0 |
| wesad | train | 56,566 | 0 | 55,171 | 1,395 |
| wesad | validation | 11,300 | 0 | 11,283 | 17 |
| wesad | test | 18,987 | 0 | 18,716 | 271 |

WESAD ECG-derived HR estimates failed the adapter quality threshold for all windows in these cached splits; they remain masked and were excluded from HR loss and metrics. PPG-DaLiA was the only dataset with valid held-out HR targets.
