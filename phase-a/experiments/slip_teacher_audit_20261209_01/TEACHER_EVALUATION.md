# Teacher Evaluation

## Original UCI HAR CNN

The original checkpoint `phase-a\student\checkpoints\tiny_1d_cnn_uci_har_fp32.keras` (SHA-256 `b039fabc475c19d8b47d01375683ad92042248898d0975f1275a5b59a9c9ef2a`) was evaluated on the recorded seed-42 split with the original adapter, train-fitted normalization, 100 × 12 ordering, and no retraining. Reproduction matches the saved test result exactly: **79.52% accuracy / 0.7957 macro-F1** on 2,075 test windows. Validation was **92.52% / 0.9228 macro-F1** on 1,711 windows. The saved INT8 CNN reached **79.33% / 0.7940** on the same test windows. It has 7,302 parameters; TFLite file size is 18,568 bytes.

CNN probabilities, `log(p)` soft logits, predictions, confidence, labels, participants and exact sample IDs were cached for train/validation/test in `cnn_teacher_logits/uci_har_{split}_soft_targets.npz`. Since the model ends in softmax, `log(p)` is equivalent to pre-softmax logits up to an additive row constant, which cancels in temperature-scaled softmax/KL. IDs and labels were checked against all UCI cache rows before saving. Train targets are for later distillation; held-out targets were used only for evaluation.

## Frozen SLIP linear probes

All probes used existing 640-D embeddings. Feature mean/scale and HR target mean/scale were fitted on train participants only. Linear heads were selected by validation macro-F1 (classification) or MAE (HR); test metrics were computed after selection. Seed 42, CPU only, 2,048-row update batches, AdamW, validation early stopping. No SLIP parameter changed.

| Task | Train labeled windows | Validation accuracy / macro-F1 or MAE | Test accuracy / macro-F1 or MAE, RMSE, correlation |
|---|---:|---:|---:|
| uci_har | 6,513 | 0.6698 / 0.6633 | 0.6193 / 0.6206 |
| pamap2 | 11,546 | 0.5091 / 0.3240 | 0.4925 / 0.3056 |
| sleep | 132,064 | 0.3137 / 0.2568 | 0.3165 / 0.2590 |
| PPG-DaLiA HR | 44,524 | MAE 11.61 bpm | MAE 15.19 bpm; RMSE 19.83; r=0.549 |

PAMAP2 macro-F1 uses all 18 native classes; six classes have zero support in the locked test partition. Full support/precision/recall per class and per participant is present in JSON. Sleep has all five classes represented. All test windows belong to participants in the pre-existing test manifest.

## Small frozen-embedding MLP pilots

A 640→128→output ReLU MLP was trained on cached embeddings only (not on sensor encoder weights). Validation determined checkpoint selection and whether a test evaluation was warranted: threshold was +0.03 macro-F1 for classification, or 0.5 bpm HR MAE reduction. Test was evaluated only for tasks clearing that validation threshold.

| Task | Validation result | Validation gain vs linear | Test evaluation |
|---|---|---:|---|
| uci_har | accuracy 0.7253; macro-F1 0.7244 | +0.0610 macro-F1 | accuracy 0.6554; macro-F1 0.6623 |
| pamap2 | accuracy 0.5168; macro-F1 0.3243 | +0.0003 macro-F1 | Skipped by validation gate |
| sleep | accuracy 0.3637; macro-F1 0.2280 | -0.0288 macro-F1 | Skipped by validation gate |
| heart_rate | MAE 9.67 bpm; r=0.683 | 1.94 bpm MAE reduction | MAE 13.02; RMSE 17.73; r=0.679 |

The UCI MLP test result (65.54% accuracy / 0.6623 macro-F1) remains below the specialist CNN. The HR MLP improved over the linear probe but remains worse than the existing multitask student's HR error. PAMAP2's +0.0003 validation macro-F1 did not clear the gate; BIDSleep macro-F1 declined, so neither was tested with the MLP.

## Interpretation

Original SLIP embeddings contain useful activity information (especially on PAMAP2 relative to the current student) but are not uniformly strong: linear BIDSleep and HR results are limited. The UCI CNN is a much stronger UCI-specific teacher. This evidence supports keeping frozen SLIP as a complementary representation teacher and using CNN soft-logit targets only for UCI HAR. It does not yet show that combined student distillation improves over either alone.
