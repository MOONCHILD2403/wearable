# SLIP Adaptation Decision

## Decision

**Keep the original SLIP checkpoint frozen. Do not adapt its sensor encoder in this phase.** The checkpoint is local and hashed in `static_audit_final.json`; all existing teacher embeddings remain intact. Encoder adaptation would invalidate these embeddings and historically required about 76,374 seconds of extraction for the current cache, so the evidence does not justify paying that cost yet.

## Cheap adaptation evidence

The fixed linear-probe baseline gave test accuracy/macro-F1 of 61.93%/0.6206 on UCI HAR and 49.25%/0.3056 on PAMAP2, but BIDSleep was 31.65%/0.2590 and PPG-DaLiA HR MAE/RMSE was 15.19/19.83 bpm. The nonlinear frozen-embedding head improved validation UCI macro-F1 by 0.0610 and HR validation MAE by 1.94 bpm, clearing pre-set gates. On test it reached UCI 65.54%/0.6623 and HR MAE/RMSE 13.02/17.73 bpm. It did not surpass the specialist CNN for UCI or the current multitask HR head.

PAMAP2's MLP validation macro-F1 gain was only 0.0003 and sleep macro-F1 fell by 0.0288, so their test MLP evaluations were skipped. This is evidence for nonlinear task heads on a frozen representation in selected tasks, not evidence that updating SLIP encoder weights improves representations.

## Recommendation

Use original frozen SLIP as a complementary embedding teacher for activity/multitask research, with task-specific weights and masks. Add the original UCI CNN as a separate UCI-only teacher. Do not apply the CNN's logits to PAMAP2, sleep or HR. Defer self-supervised or supervised SLIP encoder adaptation until controlled student validation shows a gap that frozen-teacher/head changes cannot address.

No new cache was generated; no checkpoint was replaced. Full details and validation/test participant results are in `teacher_linear_probe_metrics.json` and `frozen_slip_mlp_pilot_metrics.json`.
