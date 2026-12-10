# Final FP32 teacher/student quality improvement

## Current state

- Validation-selected teacher checkpoints locked. Activity retained prior TCN; sleep, HR and WESAD selected the new quality candidates.
- Teacher readiness evaluation passed against train-only baselines and prior Student A. The teacher test report is fixed and no test metric is used for subsequent training or model selection.
- New semantic targets were generated on train/validation participants; train-fitted hierarchy targets/scalers were verified and reused from `custom_teachers_student_20261210_01`.
- Student A/B training is the next stage; no quantization or deployment work is in scope.

## Resume commands

Run at project root; all checkpoints and metric files are per epoch and resume-checked by configuration hash.

```powershell
$env:TQDM_DISABLE='1'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
$py='D:/venvs/wearable-torch-cu128/Scripts/python.exe'
& $py phase-a/experiments/custom_teacher_quality_20261210_01/train_students.py --variant A_supervised *> phase-a/experiments/custom_teacher_quality_20261210_01/student_A.log
& $py phase-a/experiments/custom_teacher_quality_20261210_01/train_students.py --variant B_custom_distilled *> phase-a/experiments/custom_teacher_quality_20261210_01/student_B.log
& $py phase-a/experiments/custom_teacher_quality_20261210_01/select_student.py *> phase-a/experiments/custom_teacher_quality_20261210_01/select_student.log
& $py phase-a/experiments/custom_teacher_quality_20261210_01/evaluate_fp32_test.py *> phase-a/experiments/custom_teacher_quality_20261210_01/student_test.log
```

The selected teacher record is `teacher_selection.json`; teacher test readiness is `teacher_readiness_test.json`. Read verbose logs with `Get-Content <log> -Tail 30`.
