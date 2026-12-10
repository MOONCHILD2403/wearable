"""Create a 10-participant BIDSleep subset using NTFS hard links only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parent
SOURCE = Path(r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1")
TARGET = Path(r"D:\Datasets\BIDSleep_subset_10")


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader(); w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--create-hardlinks", action="store_true", help="perform non-destructive link creation")
    args = parser.parse_args()
    if not args.create_hardlinks:
        raise SystemExit("Pass --create-hardlinks to create the new subset; this script never deletes source files.")
    if TARGET.exists():
        raise FileExistsError(f"Refusing to reuse existing destination {TARGET}")
    if SOURCE.stat().st_dev != TARGET.parent.stat().st_dev:
        raise OSError("Source and destination are not on the same filesystem; refusing to copy instead")

    audit = json.loads((RUN / "storage_audit.json").read_text(encoding="utf-8"))
    qa = json.loads((RUN / "subset_candidate_validation.json").read_text(encoding="utf-8"))
    if qa.get("status") != "passed" or qa.get("errors"):
        raise RuntimeError("Candidate adapter validation did not pass")
    selected = {pid for group in audit["proposed_subset_participants"].values() for pid in group}
    rows = list(csv.DictReader((RUN / "file_manifest.csv").open(encoding="utf-8", newline="")))
    retained, deletion = [], []
    for row in rows:
        pid = row["participant_id"] or ""
        if not pid or pid in selected:
            retained.append({"source_relative_path": row["relative_path"],
                             "subset_relative_path": row["relative_path"],
                             "participant_id": pid or "ROOT_METADATA", "split": row["split"],
                             "size_bytes": int(row["size_bytes"]), "sha256": row["sha256"],
                             "reason_retained": "root metadata" if not pid else "selected participant; preserves all night files and labels"})
        else:
            deletion.append({"source_relative_path": row["relative_path"], "participant_id": pid,
                             "split": row["split"], "size_bytes": int(row["size_bytes"]),
                             "sha256": row["sha256"], "nlink_before_subset": int(row["nlink_before"]),
                             "reason_proposed": "participant outside the selected 6/2/2 representative subset; deletion requires separate explicit approval"})

    # Validate the source official checksum list against the current full scan.
    scanned = {r["relative_path"].replace("\\", "/"): r["sha256"] for r in rows}
    checksums = []
    checksum_path = SOURCE / "SHA256SUMS.txt"
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        rel = rel.lstrip("* ").replace("\\", "/")
        actual = scanned.get(rel)
        checksums.append({"relative_path": rel, "expected": expected, "actual": actual,
                          "matched": actual == expected})
    if not checksums or any(not x["matched"] for x in checksums):
        raise RuntimeError(f"Official source checksum validation failed: {sum(not x['matched'] for x in checksums)} mismatches")

    retained_bytes = sum(x["size_bytes"] for x in retained)
    expected_recovery = sum(x["size_bytes"] for x in deletion if x["nlink_before_subset"] == 1)
    write_csv(RUN / "retained_manifest.csv", retained, list(retained[0]))
    write_csv(RUN / "proposed_deletion_manifest.csv", deletion, list(deletion[0]))
    (RUN / "official_checksum_verification.json").write_text(json.dumps({
        "source": str(checksum_path), "entries": len(checksums),
        "matched": sum(x["matched"] for x in checksums), "mismatched": [x for x in checksums if not x["matched"]],
    }, indent=2), encoding="utf-8")
    plan = {"source_root": str(SOURCE), "subset_root": str(TARGET),
            "retained_participants_by_existing_split": audit["proposed_subset_participants"],
            "retained_file_entries_including_root_metadata": len(retained),
            "retained_logical_bytes": retained_bytes,
            "proposed_delete_file_entries": len(deletion),
            "proposed_delete_logical_bytes": sum(x["size_bytes"] for x in deletion),
            "expected_physical_bytes_recovered_if_approved": expected_recovery,
            "source_and_destination_same_ntfs_volume": True,
            "all_source_checksum_entries_verified_now": len(checksums),
            "hardlinks_created": False, "deletion_performed": False,
            "approval_required_before_any_source_deletion": True,
            "delete_scope": "Only the exact paths in proposed_deletion_manifest.csv; root-level official metadata is excluded."}
    (RUN / "deletion_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    created = []
    try:
        TARGET.mkdir(parents=False)
        for row in retained:
            src = SOURCE / Path(row["source_relative_path"])
            dst = TARGET / Path(row["subset_relative_path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            created.append(dst)
        # Write subset-specific integrity metadata; do not alter the source metadata.
        (TARGET / "SUBSET_MANIFEST.json").write_text(json.dumps({
            "source_root": str(SOURCE), "created_utc": datetime.now(timezone.utc).isoformat(),
            "participants_by_existing_split": audit["proposed_subset_participants"],
            "source_sha256_entries_verified": len(checksums),
            "selected_participant_files": len([r for r in retained if r["participant_id"] != "ROOT_METADATA"]),
            "adapter_validation": "passed on source participants before linking; see subset_candidate_validation.json",
            "storage_note": "All retained source files are same-volume hard links. The full-source SHA256SUMS.txt is retained unchanged and its entries refer to the original full dataset.",
        }, indent=2), encoding="utf-8")
        created.append(TARGET / "SUBSET_MANIFEST.json")
        # Confirm byte identity and hard-link counts for every retained source file.
        for row in retained:
            src = SOURCE / Path(row["source_relative_path"])
            dst = TARGET / Path(row["subset_relative_path"])
            if not dst.is_file() or dst.stat().st_size != int(row["size_bytes"]):
                raise RuntimeError(f"Subset file size mismatch: {dst}")
            if dst.stat().st_nlink < 2 or hash_file(dst) != row["sha256"]:
                raise RuntimeError(f"Subset hard-link or hash verification failed: {dst}")
        plan["hardlinks_created"] = True
        plan["verified_retained_file_entries"] = len(retained)
        (RUN / "deletion_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps(plan, indent=2))
    except Exception:
        # Only remove links/directories created beneath the newly created target.
        if TARGET.resolve() != Path(r"D:\Datasets\BIDSleep_subset_10").resolve() or TARGET.is_symlink():
            raise RuntimeError(f"Cleanup target failed safety check: {TARGET}")
        for p in reversed(created):
            if p.is_file() or p.is_symlink():
                p.unlink(missing_ok=True)
        if TARGET.exists():
            for base, dirs, names in os.walk(TARGET, topdown=False):
                for name in names:
                    (Path(base) / name).unlink(missing_ok=True)
                for name in dirs:
                    (Path(base) / name).rmdir()
            TARGET.rmdir()
        raise


if __name__ == "__main__":
    main()
