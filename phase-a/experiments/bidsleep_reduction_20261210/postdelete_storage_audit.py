"""Verify post-delete BIDSleep retention, stage coverage and physical allocation."""
from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import shutil
from ctypes import wintypes
from pathlib import Path

RUN = Path(__file__).resolve().parent
PLAN = json.loads((RUN / "deletion_plan.json").read_text(encoding="utf-8"))
EXECUTION = json.loads((RUN / "deletion_execution_report.json").read_text(encoding="utf-8"))
SCAN = json.loads((RUN / "subset_postdelete_validation_20261210.json").read_text(encoding="utf-8"))
SOURCE = Path(PLAN["source_root"])
SUBSET = Path(PLAN["subset_root"])
RETAINED = list(csv.DictReader((RUN / "retained_manifest.csv").open(newline="", encoding="utf-8-sig")))
DELETES = list(csv.DictReader((RUN / "proposed_deletion_manifest.csv").open(newline="", encoding="utf-8-sig")))

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
get_size = kernel32.GetCompressedFileSizeW
get_size.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
get_size.restype = wintypes.DWORD

def allocated_bytes(path: Path) -> int:
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = get_size(str(path), ctypes.byref(high))
    error = ctypes.get_last_error()
    if low == 0xFFFFFFFF and error:
        raise OSError(error, f"GetCompressedFileSizeW failed: {path}")
    return (int(high.value) << 32) | int(low)

missing_deleted = [r["source_relative_path"] for r in DELETES if (SOURCE / r["source_relative_path"]).exists()]
retained_errors: list[str] = []
logical = allocated = 0
for row in RETAINED:
    src = SOURCE / row["source_relative_path"]
    sub = SUBSET / row["subset_relative_path"]
    try:
        if not src.is_file() or not sub.is_file():
            raise ValueError("missing retained file")
        if src.stat().st_size != int(row["size_bytes"]) or sha256(sub) != row["sha256"]:
            raise ValueError("retained size/hash mismatch")
        if (src.stat().st_dev, src.stat().st_ino) != (sub.stat().st_dev, sub.stat().st_ino):
            raise ValueError("retained source/subset entries are no longer the same hard link")
        logical += int(row["size_bytes"])
        allocated += allocated_bytes(src)
    except Exception as exc:
        retained_errors.append(f"{row['source_relative_path']}: {exc}")

stages = ["WAKE", "N1", "N2", "N3", "REM"]
stage_coverage = SCAN.get("all_supported_stages_per_split", {})
stage_ok = all(all(int(stage_coverage.get(split, {}).get(stage, 0)) > 0 for stage in stages)
               for split in ("train", "validation", "test"))
free = shutil.disk_usage(SOURCE).free
report = {
    "status": "passed" if not missing_deleted and not retained_errors and stage_ok and EXECUTION.get("deleted_path_count") == 825 else "failed",
    "deleted_manifest_paths_remaining": len(missing_deleted),
    "deleted_manifest_paths_remaining_examples": missing_deleted[:10],
    "retained_manifest_entries_verified": len(RETAINED) - len(retained_errors),
    "retained_errors": retained_errors[:20],
    "retained_logical_bytes": logical,
    "retained_allocated_bytes_getcompressedfilesizew": allocated,
    "retained_unique_physical_bytes_hardlink_aware": allocated,
    "source_and_subset_are_hardlinked_not_double_counted": True,
    "remaining_bidsleep_payload_gib": round(allocated / (1024 ** 3), 3),
    "remaining_subset_logical_gib": round(logical / (1024 ** 3), 3),
    "five_scored_stages_present_in_all_splits": stage_ok,
    "per_split_stage_counts": stage_coverage,
    "d_drive_free_bytes_after_gpu_environment_install": free,
    "actual_free_space_recovered_at_unlink_time_bytes": EXECUTION.get("observed_free_space_increase_bytes"),
}
(RUN / "postdelete_storage_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
if report["status"] != "passed":
    raise SystemExit(1)
