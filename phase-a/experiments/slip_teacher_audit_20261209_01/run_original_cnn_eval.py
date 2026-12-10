"""Reproduce UCI HAR CNN evaluation and cache sample-ID-aligned soft targets."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import psutil
import tensorflow as tf

from common import OUT, classification_metrics

PHASE_A = OUT.parents[1]
ROOT = OUT.parents[2]
sys.path.insert(0, str(PHASE_A))
from preprocessing.uci_har_adapter import UCI_HAR_ACTIVITIES
from student.config import (ACTIVITY_CLASSES, CHECKPOINT_ROOT, INPUT_CHANNELS,
                            INPUT_SAMPLES, RAW_DATA_ROOT, SCHEMA_PATH)
from student.dataset_pipeline import DatasetSplit, make_adapter, normalize_from_training, _window_to_array

BASELINE_REPORT = PHASE_A / "artifacts" / "student_evaluation_report.json"
MODEL_PATH = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_fp32.keras"
SEED = 42


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_split(adapter, participants, split_name):
    class_to_index = {name: idx for idx, name in enumerate(ACTIVITY_CLASSES)}
    xs=[]; ys=[]; ids=[]; used=[]; window_subjects=[]
    for participant in sorted(participants):
        for window in adapter.load_participant_windows(participant, window_sec=2.0, overlap_sec=1.0):
            if window.label not in class_to_index:
                continue
            xs.append(_window_to_array(window)); ys.append(class_to_index[window.label])
            ids.append(window.window_id); used.append(participant); window_subjects.append(participant)
    if not xs:
        raise RuntimeError(f"No UCI HAR windows for {split_name}")
    return DatasetSplit(np.stack(xs), np.asarray(ys, dtype=np.int64), sorted(set(used)), window_subjects), {
        "sample_id": np.asarray(ids, dtype=str), "participant_id": np.asarray(used, dtype=str)}


def _cache_ids(split):
    from common import shard_paths, task_rows
    ids=[]; labels=[]; participants=[]
    for path in shard_paths("uci_har", split):
        _, y, sample_ids, pids = task_rows(path, "uci_har")
        ids.extend(sample_ids.tolist()); labels.extend(y.tolist()); participants.extend(pids.tolist())
    return np.asarray(ids, dtype=str), np.asarray(labels, dtype=np.int64), np.asarray(participants, dtype=str)


def main():
    started = time.perf_counter()
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    adapter = make_adapter(RAW_DATA_ROOT, SCHEMA_PATH)
    partitions = baseline["split_subjects"]
    split_data = {s: _load_split(adapter, partitions[s], s) for s in ("train", "validation", "test")}
    normalize_from_training(*(split_data[s][0] for s in ("train", "validation", "test")))
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model_sha = _sha256(MODEL_PATH)
    results = {"checkpoint": str(MODEL_PATH.relative_to(ROOT)), "checkpoint_sha256": model_sha,
               "split_subjects": partitions, "input_shape": [INPUT_SAMPLES, INPUT_CHANNELS],
               "normalization": baseline["normalization"], "classes": list(ACTIVITY_CLASSES),
               "seed": SEED, "cache_alignment": {}, "splits": {}}
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    pred_dir = OUT / "cnn_teacher_logits"
    if (OUT / "cnn_teacher_evaluation.json").exists() or pred_dir.exists():
        raise FileExistsError("This run already contains CNN outputs; choose a new run_id to repeat it")
    pred_dir.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        data, keys = split_data[split]
        cache_ids, cache_y, cache_pids = _cache_ids(split)
        if (len(set(keys["sample_id"].tolist())) != len(keys["sample_id"]) or
                set(keys["sample_id"].tolist()) != set(cache_ids.tolist())):
            raise RuntimeError(f"CNN/cache sample-ID mismatch in {split}")
        cache_order = {sid: i for i, sid in enumerate(cache_ids)}
        cache_labels_by_id = {sid: int(cache_y[i]) for i, sid in enumerate(cache_ids)}
        if any(cache_labels_by_id[sid] != int(y) for sid, y in zip(keys["sample_id"], data.y)):
            raise RuntimeError(f"CNN/cache label mismatch in {split}")
        probabilities = model.predict(data.x, batch_size=128, verbose=0).astype(np.float32)
        probabilities = np.clip(probabilities, 1e-7, 1.0)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        # The saved CNN ends in softmax. log(p) is a valid teacher-logit
        # representative up to an additive row constant, which cancels in KL.
        soft_logits = np.log(probabilities).astype(np.float32)
        predicted = probabilities.argmax(axis=1).astype(np.int64)
        confidence = probabilities.max(axis=1).astype(np.float32)
        payload = {"sample_id": keys["sample_id"], "participant_id": keys["participant_id"],
                   "label": data.y, "probabilities": probabilities,
                   "soft_logits": soft_logits, "prediction": predicted, "confidence": confidence}
        np.savez_compressed(pred_dir / f"uci_har_{split}_soft_targets.npz", **payload)
        split_result = {"samples": len(data.y), "participants": sorted(set(keys["participant_id"].tolist())),
                        "metrics": classification_metrics(data.y, predicted, list(ACTIVITY_CLASSES)),
                        "sample_id_cache_alignment": {"same_id_set": True, "unique_ids": len(set(keys["sample_id"].tolist())),
                                                      "cache_rows": len(cache_ids)},
                        "mean_max_confidence": float(confidence.mean()),
                        "low_confidence_below_0_5": int((confidence < 0.5).sum()),
                        "prediction_file": str((pred_dir / f"uci_har_{split}_soft_targets.npz").relative_to(ROOT))}
        per_participant = {}
        for participant in sorted(set(keys["participant_id"].tolist())):
            mask = keys["participant_id"] == participant
            per_participant[participant] = classification_metrics(data.y[mask], predicted[mask], list(ACTIVITY_CLASSES))
        split_result["per_participant"] = per_participant
        if split != "train":
            results["splits"][split] = split_result
        else:
            results["training_soft_targets"] = {k: split_result[k] for k in
                ("samples", "participants", "sample_id_cache_alignment", "prediction_file")}
        peak_rss = max(peak_rss, process.memory_info().rss)
    results["expected_reference"] = {"test_accuracy": baseline["test"]["accuracy"],
                                     "test_macro_f1": baseline["test"]["macro_f1"]}
    results["elapsed_seconds"] = time.perf_counter() - started
    results["peak_rss_bytes_observed"] = peak_rss
    results["soft_logit_definition"] = "log of saved softmax probabilities; differs from pre-softmax logits by per-row constant and preserves temperature softmax/KL"
    (OUT / "cnn_teacher_evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s: results["splits"][s]["metrics"] for s in results["splits"]}, indent=2))
    print("seconds", results["elapsed_seconds"], "peak_rss", peak_rss)


if __name__ == "__main__":
    main()
