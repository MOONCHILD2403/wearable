"""Execute the already-approved exact-file BIDSleep deletion manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
PLAN = json.loads((RUN / "deletion_plan.json").read_text(encoding="utf-8"))
PREFLIGHT = json.loads((RUN / "predelete_safety_check.json").read_text(encoding="utf-8"))
SCAN = json.loads((RUN / "subset_predelete_validation_20261210.json").read_text(encoding="utf-8"))
SOURCE = Path(PLAN["source_root"]).resolve()
SUBSET = Path(PLAN["subset_root"]).resolve()
ROWS = list(csv.DictReader((RUN / "proposed_deletion_manifest.csv").open(newline="", encoding="utf-8-sig")))
RETAINED = list(csv.DictReader((RUN / "retained_manifest.csv").open(newline="", encoding="utf-8-sig")))
selected = {p for ids in PLAN["retained_participants_by_existing_split"].values() for p in ids}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()

def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

if PREFLIGHT.get("status") != "passed" or PREFLIGHT.get("proposed_path_count") != 825:
    raise RuntimeError("Final predelete safety gate did not pass")
if SCAN.get("status") != "passed" or len(SCAN.get("participants", {})) != 10:
    raise RuntimeError("Required predelete subset adapter scan did not pass")
if len(ROWS) != 825 or len(RETAINED) != 238:
    raise RuntimeError("Manifest counts differ from the approved plan")
if PLAN.get("deletion_performed"):
    raise RuntimeError("Plan already records deletion performed; refusing to repeat")

# Revalidate all listed entries immediately before unlinking any of them.
preflight_errors: list[str] = []
seen: set[str] = set()
for row in ROWS:
    relstr = row["source_relative_path"]
    rel = Path(relstr)
    path = SOURCE / rel
    if relstr in seen:
        preflight_errors.append(f"duplicate:{relstr}")
    seen.add(relstr)
    if row["participant_id"] in selected or row["participant_id"] in ("", "ROOT_METADATA"):
        preflight_errors.append(f"retained_or_metadata:{relstr}")
    if not inside(path.resolve(), SOURCE) or not path.is_file():
        preflight_errors.append(f"missing_or_unsafe:{relstr}")
        continue
    if path.stat().st_size != int(row["size_bytes"]) or sha256(path) != row["sha256"]:
        preflight_errors.append(f"size_or_hash_changed:{relstr}")
    if os.stat(path).st_nlink != 1 or os.stat(path).st_nlink != int(row["nlink_before_subset"]):
        preflight_errors.append(f"link_count_changed:{relstr}")
if preflight_errors:
    raise RuntimeError(f"No files deleted; {len(preflight_errors)} final revalidation issue(s): {preflight_errors[:10]}")

# Verify retained subset entries one last time before starting the irreversible step.
retained_errors: list[str] = []
for row in RETAINED:
    path = SUBSET / Path(row["subset_relative_path"])
    if not inside(path.resolve(), SUBSET) or not path.is_file() or path.stat().st_size != int(row["size_bytes"]):
        retained_errors.append(row["subset_relative_path"])
    elif sha256(path) != row["sha256"]:
        retained_errors.append(row["subset_relative_path"])
if retained_errors:
    raise RuntimeError(f"No files deleted; retained subset changed: {retained_errors[:10]}")

before = __import__("shutil").disk_usage(SOURCE)
started = time.perf_counter()
deleted: list[str] = []
failures: list[dict[str, str]] = []
for row in ROWS:
    path = SOURCE / Path(row["source_relative_path"])
    try:
        path.unlink()
        deleted.append(row["source_relative_path"])
    except Exception as exc:  # preserve exact partial progress if Windows refuses a path
        failures.append({"path": row["source_relative_path"], "error": repr(exc)})
        break
after = __import__("shutil").disk_usage(SOURCE)
report = {
    "status": "passed" if len(deleted) == 825 and not failures else "partial_or_failed",
    "approved_manifest": str(RUN / "proposed_deletion_manifest.csv"),
    "deleted_path_count": len(deleted),
    "deleted_paths_sha256": hashlib.sha256("\n".join(deleted).encode("utf-8")).hexdigest(),
    "deleted_paths": deleted,
    "failure": failures,
    "logical_bytes_removed": sum(int(row["size_bytes"]) for row in ROWS[:len(deleted)]),
    "manifest_allocated_bytes_for_deleted_paths": sum(int(row["allocated_bytes"]) for row in ROWS[:len(deleted)]),
    "volume_free_bytes_before": before.free,
    "volume_free_bytes_after": after.free,
    "observed_free_space_increase_bytes": after.free - before.free,
    "elapsed_seconds": time.perf_counter() - started,
    "subset_root_preserved": SUBSET.exists(),
}
(RUN / "deletion_execution_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "deleted_paths"}, indent=2))
if report["status"] != "passed":
    raise SystemExit(1)
