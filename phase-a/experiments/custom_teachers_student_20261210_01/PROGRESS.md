# Custom teachers → FP32 Student 1 progress

## State: complete

- Four specialist teachers trained from random initialization; best-validation checkpoints saved.
- Train/validation custom teacher outputs and masked hierarchy targets cached. Test targets were not used for training or selection.
- Matched shared Student 1 A/B completed; validation selected A supervised at epoch 14 (0.5127558) over B at epoch 16 (0.5082141).
- Selected checkpoint: `student1_selected_fp32.pt` (SHA-256 is in `student_selection.json`). Held-out teacher/A/B evaluation ran after selection and includes each exact test sample ID, ID digest, per-class metrics and confusion matrices.
- Reproducible single/batch inference is `infer_student1.py`; its one-window CLI smoke run passed on a held-out UCI HAR cache window and returned all heads plus quality predictions.
- Final report: `phase-a/artifacts/custom_teachers_student1_fp32_report.md`. No Student 2, quantization, TFLite, firmware or Renode work was started.

## Reproduction / resume commands

Run from the project root. Completed teacher/student scripts detect and skip finished checkpoints; interrupted runs resume from the saved last checkpoint. These commands write logs in this run folder.

```powershell
$env:TQDM_DISABLE='1'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
$py='D:/venvs/wearable-torch-cu128/Scripts/python.exe'
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_teachers.py --teacher activity *> phase-a/experiments/custom_teachers_student_20261210_01/teachers_activity.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_teachers.py --teacher sleep *> phase-a/experiments/custom_teachers_student_20261210_01/teachers_sleep.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_teachers.py --teacher hr *> phase-a/experiments/custom_teachers_student_20261210_01/teachers_hr.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_teachers.py --teacher wesad *> phase-a/experiments/custom_teachers_student_20261210_01/teachers_wesad.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/cache_teacher_targets.py *> phase-a/experiments/custom_teachers_student_20261210_01/target_cache.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_students.py --variant A_supervised *> phase-a/experiments/custom_teachers_student_20261210_01/student_A.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/train_students.py --variant B_custom_distilled *> phase-a/experiments/custom_teachers_student_20261210_01/student_B.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/select_student.py *> phase-a/experiments/custom_teachers_student_20261210_01/select_student.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/build_wesad_labels.py --split test *> phase-a/experiments/custom_teachers_student_20261210_01/wesad_test_labels.log
& $py phase-a/experiments/custom_teachers_student_20261210_01/evaluate_fp32_test.py *> phase-a/experiments/custom_teachers_student_20261210_01/test_evaluation.log
```

Read verbose logs using `Get-Content <log> -Tail 30`. Do not rebuild source data or regenerate unrelated caches.
