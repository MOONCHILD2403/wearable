# Student Experiments and Decision Gate

## Existing baseline evidence reused

No previous student artifact was overwritten. The matched Phase 2 supervised-only and SLIP-distilled runs used the same 139,774-parameter architecture and participant splits, with eight training epochs on CPU. They are recorded as historical A/B baselines, not rerun in this audit.

Machine-readable reused baselines, current FP32/INT8 metrics and A–D status are bundled in [`student_experiment_metrics.json`](student_experiment_metrics.json).

| Existing variant | UCI HAR acc / macro-F1 | PAMAP2 acc / macro-F1 | BIDSleep acc / macro-F1 | PPG-DaLiA HR MAE / RMSE | Training time |
|---|---:|---:|---:|---:|---:|
| A supervised-only | 0.2742 / 0.1752 | 0.2070 / 0.0854 | 0.3725 / 0.1089 | 11.35 / 16.41 bpm | 606.8 s |
| B SLIP representation KD | 0.4810 / 0.3969 | 0.1506 / 0.0848 | 0.3770 / 0.1491 | 9.48 / 13.91 bpm | 540.7 s |

## Current selected multitask checkpoint and INT8 evaluation

No new student was selected. The existing distilled checkpoint and QAT export remain the selected experimental multitask artifacts. The 139,774-parameter FP32 student has 57,214 parameters in its deployed graph.

| Task | FP32 accuracy / macro-F1 or MAE/RMSE | INT8 accuracy / macro-F1 or MAE/RMSE |
|---|---:|---:|
| UCI HAR | 0.5147 / 0.4901 | 0.5181 / 0.4965 |
| PAMAP2 | 0.1891 / 0.1021 | 0.1949 / 0.1035 |
| BIDSleep | 0.3778 / 0.1547 | 0.3779 / 0.1583 |
| PPG-DaLiA HR | 9.52 / 14.10 bpm | 9.50 / 13.98 bpm |

The original specialist CNN remains the best UCI model (7,302 parameters; FP32 79.52%/0.7957, INT8 79.33%/0.7940). Frozen SLIP linear probes exceed the multitask student on UCI and PAMAP2 activity, but not BIDSleep accuracy or HR regression. This supports testing improved student objectives, but does not identify shared-encoder interference as the cause.

## Requested controlled experiments

| Experiment | Status in this run | Reason / available evidence |
|---|---|---|
| A supervised-only | Existing matched baseline reused; not rerun | Historical 8-epoch CPU result recorded above |
| B SLIP representation KD | Existing matched baseline reused; not rerun | Historical result recorded above; linear probes show complementary task information |
| C CNN soft-logit KD, UCI only | Deferred | Original CNN is a strong teacher and sample-ID-aligned soft logits are cached; full student training requires confirmation after this audit |
| D combined SLIP + CNN KD | Deferred | No evidence yet that combined losses beat either teacher; run only after C and validation-based weighting decisions |

## Answers and limits

1. **Is SLIP useful?** Yes, as a complementary frozen representation for activity. It is not uniformly strong across sleep and HR.
2. **Does encoder domain adaptation help?** Not tested; no encoder adaptation was justified by these results. Nonlinear heads on frozen embeddings helped UCI/HR validation but do not establish encoder adaptation benefit.
3. **Is the original CNN useful?** Yes, for UCI HAR only; reproduced 79.52% test accuracy and 0.7957 macro-F1.
4. **Does combined distillation win?** Unknown; C/D were not run.
5. **Which task has multitask interference?** Not causally identified. PAMAP2 accuracy and HR are potential weak points, but no matched single-task ablation exists.
6. **Best student and size?** No new student selected. Retained multitask candidate: 139,774 FP32 source parameters; 57,214 deployed INT8 graph parameters. Best UCI model remains the separate 7,302-parameter CNN.
7–8. **Student FP32/INT8 performance?** Exact same-window metrics are in the table and machine-readable evaluation JSON above.
9. **Additional training cost?** The frozen linear probes took about 71.2 CPU seconds total and MLP pilots about 51.2 seconds through validation; previous matched student A/B runs took 606.8/540.7 seconds. No new student training was performed.
10. **Is improvement worth compute/complexity?** The evidence justifies a controlled CNN-only student pilot next, because the teacher is strong and logits are already cached. Combined distillation and encoder adaptation are not yet justified. No claim of improved final student accuracy is made.

## Deferred work

Full C/D student training, loss-weight sweeps, task-specific adapter experiments, and SLIP encoder adaptation were not run. This follows the requested confirmation gate. Existing splits, caches, model checkpoints, INT8 exports and firmware were preserved.
