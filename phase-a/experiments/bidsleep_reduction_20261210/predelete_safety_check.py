"""Final read-only gate for the approved BIDSleep deletion manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

RUN = Path(__file__).resolve().parent
PLAN = json.loads((RUN / "deletion_plan.json").read_text(encoding="utf-8"))
SOURCE = Path(PLAN["source_root"]).resolve()
SUBSET = Path(PLAN["subset_root"]).resolve()
DELETES = list(csv.DictReader((RUN / "proposed_deletion_manifest.csv").open(newline="", encoding="utf-8-sig")))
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

errors: list[str] = []
if len(DELETES) != 825 or len(DELETES) != PLAN["proposed_delete_file_entries"]:
    errors.append(f"proposed_count={len(DELETES)} expected=825/plan")
if len({r["source_relative_path"] for r in DELETES}) != len(DELETES):
    errors.append("duplicate proposed paths")
if len(RETAINED) != PLAN["retained_file_entries_including_root_metadata"]:
    errors.append(f"retained_count={len(RETAINED)} differs from plan")
delete_paths = {r["source_relative_path"] for r in DELETES}
retained_paths = {r["source_relative_path"] for r in RETAINED}
overlap = sorted(delete_paths & retained_paths)
if overlap:
    errors.append(f"delete/retained overlap: {overlap[:5]}")
subset_paths = {r["subset_relative_path"] for r in RETAINED}
subset_missing: list[str] = []
subset_hash_mismatch: list[str] = []
retained_source_missing: list[str] = []
retained_source_hash_mismatch: list[str] = []
for row in RETAINED:
    sub = SUBSET / Path(row["subset_relative_path"])
    if not inside(sub.resolve(), SUBSET) or not sub.is_file():
        subset_missing.append(row["subset_relative_path"])
    elif sha256(sub) != row["sha256"]:
        subset_hash_mismatch.append(row["subset_relative_path"])
    source = SOURCE / Path(row["source_relative_path"])
    if not inside(source.resolve(), SOURCE) or not source.is_file():
        retained_source_missing.append(row["source_relative_path"])
    elif sha256(source) != row["sha256"]:
        retained_source_hash_mismatch.append(row["source_relative_path"])

proposed_missing: list[str] = []
proposed_bad_identity: list[str] = []
proposed_selected: list[str] = []
proposed_shared_metadata: list[str] = []
for row in DELETES:
    rel = Path(row["source_relative_path"])
    p = SOURCE / rel
    pid = row["participant_id"]
    if pid in selected:
        proposed_selected.append(str(rel))
    if pid in ("", "ROOT_METADATA") or "\\" not in str(rel):
        proposed_shared_metadata.append(str(rel))
    if not inside(p.resolve(), SOURCE) or not p.is_file():
        proposed_missing.append(str(rel))
        continue
    st = p.stat()
    if st.st_size != int(row["size_bytes"]) or sha256(p) != row["sha256"]:
        proposed_bad_identity.append(str(rel))
    nlink = int(os.stat(p).st_nlink)
    if nlink != int(row["nlink_before_subset"]) or nlink != 1:
        proposed_bad_identity.append(f"{rel}:nlink={nlink}")
    if str(rel) in retained_paths or str(rel) in subset_paths:
        errors.append(f"proposed path reused by retained subset: {rel}")

if subset_missing: errors.append(f"subset_missing_count={len(subset_missing)}")
if subset_hash_mismatch: errors.append(f"subset_hash_mismatch_count={len(subset_hash_mismatch)}")
if retained_source_missing: errors.append(f"retained_source_missing_count={len(retained_source_missing)}")
if retained_source_hash_mismatch: errors.append(f"retained_source_hash_mismatch_count={len(retained_source_hash_mismatch)}")
if proposed_missing: errors.append(f"proposed_missing_count={len(proposed_missing)}")
if proposed_bad_identity: errors.append(f"proposed_identity_or_link_count={len(proposed_bad_identity)}")
if proposed_selected: errors.append(f"proposed_selected_participant_count={len(proposed_selected)}")
if proposed_shared_metadata: errors.append(f"proposed_shared_metadata_count={len(proposed_shared_metadata)}")

report = {
    "status": "passed" if not errors else "failed",
    "plan_and_manifest_read": True,
    "proposed_path_count": len(DELETES),
    "all_proposed_paths_exist_and_match_size_hash_and_single_link": not proposed_missing and not proposed_bad_identity,
    "proposed_missing_count": len(proposed_missing),
    "proposed_identity_or_link_issue_count": len(proposed_bad_identity),
    "proposed_participant_ids_disjoint_from_subset": not proposed_selected,
    "proposed_shared_metadata_count": len(proposed_shared_metadata),
    "delete_retained_manifest_overlap_count": len(overlap),
    "retained_subset_file_count": len(RETAINED),
    "retained_subset_files_exist_and_hash_match": not subset_missing and not subset_hash_mismatch,
    "retained_source_files_exist_and_hash_match": not retained_source_missing and not retained_source_hash_mismatch,
    "errors": errors,
    "details": {
        "proposed_missing": proposed_missing[:20],
        "proposed_identity_or_link_issues": proposed_bad_identity[:20],
        "selected_participant_proposals": proposed_selected[:20],
        "shared_metadata_proposals": proposed_shared_metadata[:20],
        "subset_missing": subset_missing[:20],
        "subset_hash_mismatch": subset_hash_mismatch[:20],
        "retained_source_missing": retained_source_missing[:20],
        "retained_source_hash_mismatch": retained_source_hash_mismatch[:20],
    },
}
(RUN / "predelete_safety_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
if errors:
    raise SystemExit(1)
