# BIDSleep Reduction and Architecture Audit Run

Run ID: `bidsleep_reduction_20261210`. Windows PowerShell; no dependencies were installed and no raw source files were deleted.

## Outputs

- `BIDSLEEP_STORAGE_REPORT.md` — inventory, hashes, per-split subset results, deletion gate, GPU status and compatibility limits.
- `FINAL_ARCHITECTURE.md` — exactly two deployed students, teacher roles, event baseline and minimum experiment sequence.
- `storage_audit.json`, `file_manifest.csv`, `participant_summary.csv` — full streamed inventory and SHA-256s.
- `subset_final_validation.json`, `subset_linked_adapter_validation.json` — candidate and hard-linked subset adapter results.
- `retained_manifest.csv`, `proposed_deletion_manifest.csv`, `deletion_plan.json` — exact retained/deletion paths and measured NTFS allocation; plan explicitly records `deletion_performed=false`.
- `official_checksum_verification.json` — 761/761 official source checksum entries matched.
- `event_policy_baseline.log` — 50-window event/transmission replay.
- `adapter_tests.log`, `existing_dataset_integration_tests.log`, `subset_tests.log` — validation logs.

## Reproduction commands

Set progress suppression first, as required by `AGENTS.md`:

```powershell
$env:TQDM_DISABLE='1'; $env:HF_HUB_DISABLE_PROGRESS_BARS='1'
python phase-a/experiments/bidsleep_reduction_20261210/bidsleep_storage_audit.py *> run.log; Get-Content run.log -Tail 30
```

The inventory script refuses to overwrite its outputs. Copy the run folder to a new unique ID before rerunning the full hash scan. The current final participant selection is quality-checked in `subset_final_validation.json`; `create_bidsleep_hardlink_subset.py` only creates links at a previously nonexistent destination and never deletes source data.

To verify the existing hard-link subset, configure the source root and write a new result path:

```powershell
$env:BIDSLEEP_ROOT='D:\Datasets\BIDSleep_subset_10'
$env:BIDSLEEP_VALIDATION_OUTPUT='phase-a/experiments/bidsleep_reduction_20261210/subset_linked_adapter_validation_rerun.json'
python phase-a/experiments/bidsleep_reduction_20261210/validate_subset_candidates.py *> run.log; Get-Content run.log -Tail 30
$env:BIDSLEEP_SUBSET_ROOT='D:\Datasets\BIDSleep_subset_10'
$env:BIDSLEEP_SOURCE_ROOT='D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1'
python -m unittest discover -s phase-a/tests -p test_bidsleep_reduced_subset.py -v *> run.log; Get-Content run.log -Tail 30
```

The proposed deletion manifest is for review only. No removal command is provided or run; deletion requires explicit approval of the exact manifest.
