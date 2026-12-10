"""Deep but streaming audit of cached embedding shards and row metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import CACHE, OUT


def main():
    summary = {"shards_checked": 0, "windows_checked": 0, "finite_embeddings": True,
               "metadata_aligned": True, "labels_in_range": True, "quality_masks_present": True,
               "sample_ids_unique_within_dataset": True, "errors": [], "datasets": {}}
    for dataset_dir in sorted(p for p in CACHE.iterdir() if p.is_dir()):
        dataset = dataset_dir.name
        ds = {"shards": 0, "windows": 0, "active_labels": 0,
              "valid_sleep_targets": 0, "valid_hr_targets": 0, "participants_by_split": {}}
        ids_seen = set()
        for split_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            split = split_dir.name
            ds["participants_by_split"][split] = sum(1 for p in split_dir.iterdir() if p.is_dir())
            for participant_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                for shard in sorted(participant_dir.glob("shard_*.npz")):
                    with np.load(shard, allow_pickle=False) as z:
                        meta = json.loads(z["metadata"].item())
                        n = len(z["teacher_embedding"])
                        fields = ("signal", "valid_mask_packed", "activity_task", "activity", "sleep",
                                  "sleep_mask", "heart_rate", "heart_rate_mask")
                        if any(len(z[k]) != n for k in fields) or len(meta["window_id"]) != n or len(meta["window_idx"]) != n:
                            summary["metadata_aligned"] = False
                            summary["errors"].append(f"row count mismatch: {shard}")
                        if meta.get("dataset") != dataset or meta.get("split") != split or meta.get("participant_id") != participant_dir.name:
                            summary["metadata_aligned"] = False
                            summary["errors"].append(f"metadata identity mismatch: {shard}")
                        if z["teacher_embedding"].shape != (n, 640) or z["signal"].shape != (n, 10, 256) or z["valid_mask_packed"].shape != (n, 320):
                            summary["metadata_aligned"] = False
                            summary["errors"].append(f"tensor shape mismatch: {shard}")
                        if not np.isfinite(z["teacher_embedding"]).all():
                            summary["finite_embeddings"] = False
                            summary["errors"].append(f"nonfinite teacher embedding: {shard}")
                        if np.any((z["valid_mask_packed"] < 0) | (z["valid_mask_packed"] > 255)):
                            summary["quality_masks_present"] = False
                            summary["errors"].append(f"invalid packed mask bytes: {shard}")
                        ids = meta["window_id"]
                        if len(set(ids)) != n or any(value in ids_seen for value in ids):
                            summary["sample_ids_unique_within_dataset"] = False
                            summary["errors"].append(f"duplicate window ID: {shard}")
                        ids_seen.update(ids)
                        if dataset in ("uci_har", "pamap2"):
                            task = z["activity_task"].astype(str)
                            active = task == dataset
                            labels = z["activity"]
                            max_class = 5 if dataset == "uci_har" else 17
                            if not np.all(active) or np.any(labels[active] < 0) or np.any(labels[active] > max_class):
                                summary["labels_in_range"] = False
                                summary["errors"].append(f"activity label/task mismatch: {shard}")
                            ds["active_labels"] += int(active.sum())
                        sleep_mask = z["sleep_mask"].astype(bool)
                        sleep = z["sleep"]
                        if np.any(sleep[sleep_mask] < 0) or np.any(sleep[sleep_mask] > 4) or np.any(sleep_mask & (dataset != "bidsleep")):
                            summary["labels_in_range"] = False
                            summary["errors"].append(f"sleep mask/label mismatch: {shard}")
                        ds["valid_sleep_targets"] += int(sleep_mask.sum())
                        hr_mask = z["heart_rate_mask"].astype(bool)
                        hr = z["heart_rate"]
                        if np.any(~np.isfinite(hr[hr_mask])) or np.any(hr[hr_mask] < 25) or np.any(hr[hr_mask] > 240):
                            summary["labels_in_range"] = False
                            summary["errors"].append(f"HR mask/target mismatch: {shard}")
                        ds["valid_hr_targets"] += int(hr_mask.sum())
                        ds["shards"] += 1; ds["windows"] += n
                    summary["shards_checked"] += 1
                    summary["windows_checked"] += n
        summary["datasets"][dataset] = ds
    target = OUT / "cache_semantic_audit.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("shards_checked", "windows_checked", "finite_embeddings",
          "metadata_aligned", "labels_in_range", "quality_masks_present", "sample_ids_unique_within_dataset", "errors")}, indent=2))


if __name__ == "__main__":
    main()
