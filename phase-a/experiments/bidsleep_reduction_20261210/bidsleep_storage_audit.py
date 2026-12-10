"""Streaming BIDSleep inventory, SHA-256 duplicate detection, and subset proposal."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1")
OUT = Path(__file__).resolve().parent
MANIFEST = Path(__file__).resolve().parents[2] / "artifacts" / "participant_split_manifests.json"
STAGES = ["WAKE", "N1", "N2", "N3", "REM", "UNKNOWN"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def add_bucket(target, key, size):
    row = target.setdefault(key, {"files": 0, "logical_bytes": 0})
    row["files"] += 1
    row["logical_bytes"] += size


def main():
    outputs = [OUT / "storage_audit.json", OUT / "file_manifest.csv", OUT / "participant_summary.csv"]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite audit outputs: {existing}")
    split_data = json.loads(MANIFEST.read_text(encoding="utf-8"))["datasets"]["bidsleep"]["splits"]
    split_by_id = {pid: split for split, ids in split_data.items() for pid in ids}
    files = []
    for base, dirs, names in os.walk(ROOT):
        dirs.sort()
        for name in sorted(names):
            p = Path(base) / name
            rel = p.relative_to(ROOT)
            st = p.stat()
            parts = rel.parts
            participant = parts[0] if parts and parts[0].startswith("Bidslab") else None
            night = parts[1] if participant and len(parts) > 2 and parts[1].isdigit() else None
            modality = {"motion.csv": "accelerometer", "hr.csv": "heart_rate", "labels.mat": "sleep_labels"}.get(name, "metadata")
            suffix = p.suffix.lower() or "[no extension]"
            files.append({"relative_path": str(rel), "participant_id": participant, "night_id": night,
                          "split": split_by_id.get(participant), "modality": modality, "file_type": suffix,
                          "size_bytes": st.st_size, "nlink_before": st.st_nlink, "sha256": sha256(p)})
    dup = defaultdict(list)
    for row in files:
        dup[row["sha256"]].append(row)
    duplicates = [{"sha256": key, "size_bytes": rows[0]["size_bytes"], "paths": [r["relative_path"] for r in rows]}
                  for key, rows in dup.items() if len(rows) > 1]

    by_participant = {}
    modality_totals, type_totals, night_totals = {}, {}, {}
    for row in files:
        add_bucket(type_totals, row["file_type"], row["size_bytes"])
        if row["participant_id"]:
            pid = row["participant_id"]
            p = by_participant.setdefault(pid, {"split": split_by_id[pid], "files": 0, "logical_bytes": 0,
                    "nights": {}, "label_counts": Counter(), "quality": {"csv_rows": 0, "invalid_cells": 0,
                    "invalid_timestamps": 0, "nonincreasing_timestamps": 0, "csv_files": 0}})
            p["files"] += 1
            p["logical_bytes"] += row["size_bytes"]
            add_bucket(modality_totals, row["modality"], row["size_bytes"])
            if row["night_id"]:
                key = f"{pid}/{row['night_id']}"
                add_bucket(night_totals, key, row["size_bytes"])
                add_bucket(p["nights"], row["night_id"], row["size_bytes"])

    # Labels are tiny MAT files; read only those to calculate per-participant coverage.
    for row in files:
        if row["modality"] != "sleep_labels":
            continue
        mat = loadmat(ROOT / row["relative_path"], squeeze_me=True, struct_as_record=False)
        labels = np.asarray(mat.get("expert_label", [])).reshape(-1)
        counts = Counter(int(x) for x in labels if np.isfinite(x) and 0 <= int(x) <= 5)
        by_participant[row["participant_id"]]["label_counts"].update(counts)

    # Deterministic greedy selection, independently within the existing split buckets.
    global_counts = Counter()
    for p in by_participant.values():
        global_counts.update(p["label_counts"])
    total = sum(global_counts.values())
    target_dist = np.asarray([global_counts[i] / total for i in range(6)])
    quotas = {"train": 6, "validation": 2, "test": 2}
    selected = {}
    for split, quota in quotas.items():
        candidates = sorted(pid for pid, p in by_participant.items() if p["split"] == split)
        chosen = []
        for _ in range(quota):
            best = None
            for pid in candidates:
                if pid in chosen:
                    continue
                ids = chosen + [pid]
                cnt = np.sum([np.asarray([by_participant[x]["label_counts"].get(i, 0) for i in range(6)]) for x in ids], axis=0)
                dist = cnt / max(1, cnt.sum())
                coverage_penalty = int(np.count_nonzero((cnt == 0) & (target_dist > 0)))
                size = sum(by_participant[x]["logical_bytes"] for x in ids)
                score = (coverage_penalty, float(np.square(dist - target_dist).sum()), size, pid)
                if best is None or score < best[0]:
                    best = (score, pid)
            chosen.append(best[1])
        selected[split] = chosen

    for p in by_participant.values():
        p["label_counts"] = {STAGES[i]: int(p["label_counts"].get(i, 0)) for i in range(6)}
    out = {"source_root": str(ROOT), "official_audit_reference": "761/761 checksums matched on 2026-12-07",
           "file_count": len(files), "logical_bytes": sum(f["size_bytes"] for f in files),
           "participant_file_bytes": sum(f["size_bytes"] for f in files if f["participant_id"]),
           "root_metadata_file_bytes": sum(f["size_bytes"] for f in files if not f["participant_id"]),
           "duplicate_groups": duplicates, "duplicate_group_count": len(duplicates),
           "split_manifest_participant_counts": {s: len(ids) for s, ids in split_data.items()},
           "participant_storage_and_label_coverage": by_participant,
           "storage_by_modality": modality_totals, "storage_by_file_type": type_totals,
           "storage_by_night": night_totals, "proposed_subset_participants": selected,
           "selection_policy": "6/2/2 from existing participant splits; deterministic greedy label-distribution/coverage selection; size only breaks ties; quality validated separately by the existing adapter before hard-linking"}
    (OUT / "storage_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (OUT / "file_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(files[0]))
        w.writeheader(); w.writerows(files)
    with (OUT / "participant_summary.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["participant_id", "split", "nights", "files", "logical_bytes", *STAGES]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for pid, p in sorted(by_participant.items()):
            w.writerow({"participant_id": pid, "split": p["split"], "nights": len(p["nights"]),
                        "files": p["files"], "logical_bytes": p["logical_bytes"], **p["label_counts"]})
    print(json.dumps({"files": len(files), "bytes": out["logical_bytes"], "duplicate_groups": len(duplicates),
                      "selected": selected, "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
