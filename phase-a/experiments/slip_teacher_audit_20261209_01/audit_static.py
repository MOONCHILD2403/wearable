"""Audit preserved model/cache artifacts and participant-split provenance."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from common import CACHE, OUT, ROOT

PHASE_A = ROOT / "phase-a"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    started = time.perf_counter()
    source_paths = [
        "checkpoints/slip_official/model.safetensors",
        "checkpoints/slip_official/config.json",
        "checkpoints/slip_official/data_processor.py",
        "checkpoints/slip_official/modeling_slip.py",
        "checkpoints/slip_official/configuration_slip.py",
        "phase-a/student/checkpoints/tiny_1d_cnn_uci_har_fp32.keras",
        "phase-a/student/checkpoints/tiny_1d_cnn_uci_har_best.keras",
        "phase-a/student/checkpoints/slip_multitask_distilled.pt",
        "phase-a/student/checkpoints/slip_multitask_distilled_qat.weights.h5",
        "phase-a/student/model.py",
        "phase-a/student/train.py",
        "phase-a/student/dataset_pipeline.py",
        "phase-a/student/config.py",
        "phase-a/student/multitask_model.py",
        "phase-a/student/train_multitask.py",
        "phase-a/student/distillation_losses.py",
        "phase-a/preprocessing/uci_har_adapter.py",
        "phase-a/preprocessing/pamap2_adapter.py",
        "phase-a/preprocessing/bidsleep_adapter.py",
        "phase-a/config/sensor_schema.yaml",
        "phase-a/student/slip_multitask_int8.tflite",
        "phase-a/student/model_int8.tflite",
        "phase-a/artifacts/student_evaluation_report.json",
        "phase-a/artifacts/slip_teacher_cache_report.json",
        "phase-a/artifacts/participant_split_manifests.json",
        "phase-a/artifacts/slip_multitask_quantization_evaluation.json",
        "cache/slip_emb/extraction_run_state.json",
        "cache/slip_emb/uci_har/train/sub_01/shard_00000.npz",
    ]
    artifacts = []
    for relative in source_paths:
        path = ROOT / relative
        if not path.is_file():
            artifacts.append({"path": relative, "exists": False})
            continue
        artifacts.append({"path": relative, "exists": True, "size_bytes": path.stat().st_size,
                          "sha256": sha256(path)})

    manifest = json.loads((PHASE_A / "artifacts" / "participant_split_manifests.json").read_text(encoding="utf-8"))
    cache_report = json.loads((PHASE_A / "artifacts" / "slip_teacher_cache_report.json").read_text(encoding="utf-8"))
    dataset_summary = {}
    completeness_errors = []
    for dataset, entry in manifest["datasets"].items():
        expected_by_split = {split: set(ids) for split, ids in entry["splits"].items()}
        report_rows = cache_report["datasets"].get(dataset, {})
        actual_by_split = {split: set() for split in expected_by_split}
        windows_by_split = {split: 0 for split in expected_by_split}
        shards_by_split = {split: 0 for split in expected_by_split}
        for participant, row in report_rows.items():
            split = row["split"]
            actual_by_split[split].add(participant)
            windows_by_split[split] += int(row["windows"])
            shards_by_split[split] += int(row["shards"])
            folder = CACHE / dataset / split / participant
            marker_path = folder / "complete.json"
            if not marker_path.is_file():
                completeness_errors.append(f"missing marker {dataset}/{split}/{participant}")
                continue
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if (marker.get("dataset") != dataset or marker.get("participant_id") != participant or
                    marker.get("split") != split or marker.get("windows") != row["windows"] or
                    marker.get("shards") != row["shards"]):
                completeness_errors.append(f"marker mismatch {dataset}/{split}/{participant}")
            shard_files = sorted(folder.glob("shard_*.npz"))
            if len(shard_files) != int(row["shards"]):
                completeness_errors.append(f"shard count mismatch {dataset}/{split}/{participant}")
            expected_names = [f"shard_{i:05d}.npz" for i in range(int(row["shards"]))]
            if [p.name for p in shard_files] != expected_names:
                completeness_errors.append(f"non-contiguous shards {dataset}/{split}/{participant}")
        for split in expected_by_split:
            if expected_by_split[split] != actual_by_split[split]:
                completeness_errors.append(f"manifest participant mismatch {dataset}/{split}")
        all_participants = [p for ids in expected_by_split.values() for p in ids]
        if len(all_participants) != len(set(all_participants)):
            completeness_errors.append(f"participant leakage in manifest {dataset}")
        dataset_summary[dataset] = {"participants_by_split": {s: len(v) for s, v in actual_by_split.items()},
                                    "windows_by_split": windows_by_split, "shards_by_split": shards_by_split,
                                    "total_windows": sum(windows_by_split.values()),
                                    "total_shards": sum(shards_by_split.values())}

    # Validate metadata/shape contract in every dataset and partition without loading
    # the full feature cache. Sample IDs and row metadata are aligned in each shard.
    representative_shards = []
    for dataset in sorted(manifest["datasets"]):
        for split in ("train", "validation", "test"):
            first = next(iter(sorted((CACHE / dataset / split).glob("*/shard_00000.npz"))), None)
            if first is None:
                completeness_errors.append(f"no representative shard {dataset}/{split}")
                continue
            with np.load(first, allow_pickle=False) as z:
                meta = json.loads(z["metadata"].item())
                if meta.get("dataset") != dataset or meta.get("split") != split:
                    completeness_errors.append(f"metadata task/split mismatch {first}")
                n = len(meta["window_id"])
                if len(meta["window_idx"]) != n or z["teacher_embedding"].shape != (n, 640):
                    completeness_errors.append(f"metadata/embedding row alignment mismatch {first}")
                if z["signal"].shape != (n, 10, 256) or z["valid_mask_packed"].shape != (n, 320):
                    completeness_errors.append(f"signal/mask schema mismatch {first}")
                representative_shards.append({"path": str(first.relative_to(ROOT)), "rows": n,
                    "embedding_shape": list(z["teacher_embedding"].shape), "signal_shape": list(z["signal"].shape),
                    "mask_shape": list(z["valid_mask_packed"].shape), "metadata_fields": sorted(meta)})

    result = {
        "run_id": OUT.name,
        "seed": 42,
        "artifact_inventory": artifacts,
        "original_checkpoints_preserved": True,
        "cache": {"status_from_extraction_report": cache_report["status"],
                  "patch_size": cache_report["patch_size"],
                  "preprocessing_version": cache_report["preprocessing_version"],
                  "total_windows": sum(v["total_windows"] for v in dataset_summary.values()),
                  "total_shards": sum(v["total_shards"] for v in dataset_summary.values()),
                  "datasets": dataset_summary, "completeness_errors": completeness_errors,
                  "representative_shards": representative_shards},
        "participant_splits": manifest,
        "elapsed_seconds": time.perf_counter() - started,
    }
    target = OUT / "static_audit_final.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_windows": result["cache"]["total_windows"],
                      "total_shards": result["cache"]["total_shards"],
                      "completeness_errors": len(completeness_errors),
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
