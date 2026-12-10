# Run reproduction

Run ID: `slip_teacher_audit_20261209_01`. Use the existing Windows CPU PyTorch/TensorFlow environment; no installs, data downloads, SLIP reload, encoder runs, or cache extraction are required for probes.

PowerShell commands from repository root (the scripts refuse to overwrite completed outputs; choose a new run ID to repeat):

```powershell
$env:TQDM_DISABLE='1'; $env:HF_HUB_DISABLE_PROGRESS_BARS='1'
python phase-a/experiments/slip_teacher_audit_20261209_01/audit_static.py *> run.log; Get-Content run.log -Tail 30
python phase-a/experiments/slip_teacher_audit_20261209_01/validate_cache_rows.py *> run.log; Get-Content run.log -Tail 30
python phase-a/experiments/slip_teacher_audit_20261209_01/run_original_cnn_eval.py *> run.log; Get-Content run.log -Tail 30
python phase-a/experiments/slip_teacher_audit_20261209_01/run_slip_linear_probes.py *> run.log; Get-Content run.log -Tail 30
python phase-a/experiments/slip_teacher_audit_20261209_01/run_frozen_slip_mlp_pilots.py *> run.log; Get-Content run.log -Tail 30
python phase-a/experiments/slip_teacher_audit_20261209_01/write_reports.py *> run.log; Get-Content run.log -Tail 30
```

Dependencies used: Python standard library, NumPy, psutil, TensorFlow (original CNN), and existing CPU PyTorch (SLIP heads). No scikit-learn install was needed. The SLIP checkpoint was not loaded; its existing local cache was used.

The CNN evaluator needs local UCI HAR data under `phase-a/datasets/raw/uci_har`; probes need the existing `cache/slip_emb/`. All outputs are stored in this run directory. Test MLP evaluation is gated by validation metrics.
