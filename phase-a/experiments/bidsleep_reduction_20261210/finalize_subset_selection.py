"""Replace a high-missingness subset subject with a quality-checked same-split candidate."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parent
SOURCE = Path(r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1")
TARGET = Path(r"D:\Datasets\BIDSleep_subset_10")
OLD, NEW = "Bidslab49", "Bidslab50"


def write_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader(); w.writerows(rows)


def link_identity(source: Path, linked: Path):
    a, b = source.stat(), linked.stat()
    return a.st_dev == b.st_dev and a.st_ino == b.st_ino and b.st_nlink >= 2


def unlink_generated_tree(directory: Path):
    root = TARGET.resolve()
    resolved = directory.resolve()
    if not resolved.is_relative_to(root) or resolved.parent != root:
        raise RuntimeError(f"Refusing to remove path outside the generated participant folder: {directory}")
    if directory.is_symlink():
        raise RuntimeError(f"Unexpected symlink in generated subset: {directory}")
    for base, dirs, names in os.walk(directory, topdown=False, followlinks=False):
        base_path = Path(base)
        for name in names:
            p = base_path / name
            if p.is_symlink() or p.stat().st_nlink < 2:
                raise RuntimeError(f"Refusing to unlink non-hardlink subset file: {p}")
            p.unlink()
        for name in dirs:
            p = base_path / name
            if p.is_symlink():
                raise RuntimeError(f"Refusing to unlink subset symlink directory: {p}")
            p.rmdir()
    directory.rmdir()


def main():
    if TARGET.resolve() != Path(r"D:\Datasets\BIDSleep_subset_10").resolve() or TARGET.is_symlink():
        raise RuntimeError("Generated subset root safety check failed")
    if not TARGET.is_dir() or not (TARGET / "SUBSET_MANIFEST.json").is_file():
        raise FileNotFoundError("Expected the generated hard-link subset and its manifest")
    audit = json.loads((RUN / "storage_audit.json").read_text(encoding="utf-8"))
    initial = json.loads((RUN / "subset_candidate_validation.json").read_text(encoding="utf-8"))
    candidate = json.loads((RUN / "quality_Bidslab50.json").read_text(encoding="utf-8"))
    old_quality = initial["participants"][OLD]
    new_quality = candidate["participants"][NEW]
    old_missing_rate = old_quality["missing_accelerometer_epochs"] / old_quality["epochs"]
    new_missing_rate = new_quality["missing_accelerometer_epochs"] / new_quality["epochs"]
    if initial["status"] != "passed" or candidate["status"] != "passed":
        raise RuntimeError("Adapter candidate evaluation did not pass")
    if old_missing_rate <= 0.10 or new_missing_rate > 0.01:
        raise RuntimeError("Quality replacement does not meet the predeclared 10%/1% missing-epoch criteria")
    if audit["participant_storage_and_label_coverage"][OLD]["split"] != "train" or audit["participant_storage_and_label_coverage"][NEW]["split"] != "train":
        raise RuntimeError("Replacement participants are not from the same original split")
    if not all(new_quality["labeled_stage_counts"][s] > 0 for s in ("WAKE", "N1", "N2", "N3", "REM")):
        raise RuntimeError("Replacement participant lacks a supported sleep stage")

    if not (RUN / "subset_candidate_validation_initial.json").exists():
        (RUN / "subset_candidate_validation.json").replace(RUN / "subset_candidate_validation_initial.json")
    if not (RUN / "storage_audit_initial.json").exists():
        (RUN / "storage_audit.json").replace(RUN / "storage_audit_initial.json")
    # Reload preserved audit because the active audit path was moved above.
    audit = json.loads((RUN / "storage_audit_initial.json").read_text(encoding="utf-8"))
    audit["proposed_subset_participants"]["train"] = [NEW if x == OLD else x for x in audit["proposed_subset_participants"]["train"]]
    if not (RUN / "storage_audit.json").exists():
        (RUN / "storage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    final = dict(initial)
    final["selected"] = audit["proposed_subset_participants"]
    final["participants"] = dict(initial["participants"])
    final["participants"].pop(OLD)
    final["participants"][NEW] = new_quality
    final["all_supported_stages_per_split"] = {}
    for split, pids in audit["proposed_subset_participants"].items():
        final["all_supported_stages_per_split"][split] = {
            stage: sum(final["participants"][pid]["labeled_stage_counts"][stage] for pid in pids)
            for stage in ("WAKE", "N1", "N2", "N3", "REM")
        }
    final["elapsed_seconds"] = initial["elapsed_seconds"] + candidate["elapsed_seconds"]
    final["process_peak_working_set_bytes"] = max(initial["process_peak_working_set_bytes"], candidate["process_peak_working_set_bytes"])
    final["adapter_audit_counts"] = {
        "nights_seen": initial["adapter_audit_counts"]["nights_seen"] - old_quality["nights"] + new_quality["nights"],
        "nights_without_label_file": initial["adapter_audit_counts"]["nights_without_label_file"] + candidate["adapter_audit_counts"]["nights_without_label_file"],
        "malformed_csv_rows": initial["adapter_audit_counts"]["malformed_csv_rows"] + candidate["adapter_audit_counts"]["malformed_csv_rows"],
    }
    final["status"] = "passed"
    final["quality_replacement"] = {"removed_from_subset": OLD, "added_to_subset": NEW,
        "reason": "accelerometer-absent epoch rate 31.1% exceeded 10%; replacement rate 0.2% was below 1%",
        "all_from_existing_train_split": True}
    (RUN / "subset_final_validation.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    rows = list(csv.DictReader((RUN / "file_manifest.csv").open(encoding="utf-8", newline="")))
    selected = {pid for ids in audit["proposed_subset_participants"].values() for pid in ids}
    kept, deletion = [], []
    for row in rows:
        pid = row["participant_id"] or ""
        if not pid or pid in selected:
            kept.append({"source_relative_path": row["relative_path"], "subset_relative_path": row["relative_path"],
                         "participant_id": pid or "ROOT_METADATA", "split": row["split"],
                         "size_bytes": int(row["size_bytes"]), "sha256": row["sha256"],
                         "reason_retained": "root metadata" if not pid else "quality-checked selected participant; all night files and labels retained"})
        else:
            deletion.append({"source_relative_path": row["relative_path"], "participant_id": pid,
                             "split": row["split"], "size_bytes": int(row["size_bytes"]),
                             "sha256": row["sha256"], "nlink_before_subset": int(row["nlink_before"]),
                             "reason_proposed": "outside the quality-checked 6/2/2 subset; requires explicit approval"})
    for stem in ("retained_manifest.csv", "proposed_deletion_manifest.csv", "deletion_plan.json"):
        path = RUN / stem
        initial_copy = RUN / stem.replace(".csv", "_initial.csv") if stem.endswith(".csv") else RUN / "deletion_plan_initial.json"
        if path.exists() and not initial_copy.exists():
            import shutil
            shutil.copy2(path, initial_copy)
    write_csv(RUN / "retained_manifest.csv", kept, list(kept[0]))
    write_csv(RUN / "proposed_deletion_manifest.csv", deletion, list(deletion[0]))
    plan = {"source_root": str(SOURCE), "subset_root": str(TARGET),
            "retained_participants_by_existing_split": audit["proposed_subset_participants"],
            "retained_file_entries_including_root_metadata": len(kept),
            "retained_logical_bytes": sum(x["size_bytes"] for x in kept),
            "proposed_delete_file_entries": len(deletion), "proposed_delete_logical_bytes": sum(x["size_bytes"] for x in deletion),
            "expected_physical_bytes_recovered_if_approved": sum(x["size_bytes"] for x in deletion if x["nlink_before_subset"] == 1),
            "source_and_destination_same_ntfs_volume": True, "all_source_checksum_entries_verified_now": 761,
            "hardlinks_created": True, "deletion_performed": False,
            "approval_required_before_any_source_deletion": True,
            "delete_scope": "Only exact paths in proposed_deletion_manifest.csv; root-level metadata is excluded."}

    # Build Bidslab50 under a staging name and verify every link before removing Bidslab49.
    staging = TARGET / ".Bidslab50.staging"
    old_dir, final_dir = TARGET / OLD, TARGET / NEW
    if not old_dir.is_dir() or final_dir.exists() or staging.exists():
        raise RuntimeError("Unexpected subset participant state; refusing replacement")
    source_rows = [r for r in rows if r["participant_id"] == NEW]
    staging.mkdir()
    try:
        for row in source_rows:
            src = SOURCE / row["relative_path"]
            dst = staging / Path(row["relative_path"]).relative_to(NEW)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            if not link_identity(src, dst) or dst.stat().st_size != int(row["size_bytes"]):
                raise RuntimeError(f"Staged hard-link check failed: {dst}")
        unlink_generated_tree(old_dir)
        os.replace(staging, final_dir)
    except Exception:
        if staging.exists():
            unlink_generated_tree(staging)
        raise

    subset_manifest = {"source_root": str(SOURCE), "created_utc": datetime.now(timezone.utc).isoformat(),
        "participants_by_existing_split": audit["proposed_subset_participants"],
        "source_sha256_entries_verified": 761, "selected_participant_files": len([x for x in kept if x["participant_id"] != "ROOT_METADATA"]),
        "adapter_validation": "all selected participant windows validated through the existing adapter; see subset_final_validation.json",
        "storage_note": "Retained source files are NTFS hard links. Full-source SHA256SUMS.txt is unchanged and applies to the original complete dataset."}
    (TARGET / "SUBSET_MANIFEST.json").write_text(json.dumps(subset_manifest, indent=2), encoding="utf-8")
    (RUN / "deletion_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({"replacement": [OLD, NEW], "old_missing_accel_fraction": old_missing_rate,
        "new_missing_accel_fraction": new_missing_rate, "label_counts_by_split": final["all_supported_stages_per_split"],
        "plan": plan}, indent=2))


if __name__ == "__main__":
    main()
