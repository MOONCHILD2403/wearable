"""One bounded train-only quantization-aware correction for the SLIP student."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
PHASE_A = HERE.parent
ROOT = PHASE_A.parent
sys.path.insert(0, str(HERE))
from quantize_multitask import OUTPUT_NAMES, _shards, load_state, make_model

RANGE_PATH = PHASE_A / "artifacts" / "slip_multitask_qat_ranges.json"
WEIGHTS_PATH = HERE / "checkpoints" / "slip_multitask_distilled_qat.weights.h5"
REPORT_PATH = PHASE_A / "artifacts" / "slip_multitask_qat_report.json"
DATASETS = ("uci_har", "pamap2", "bidsleep", "ppg_dalia")
FEATURE_LAYER_NAMES = {
    "masked": "multiply", "valid_unit": "valid_unscale", "input_concat": "concatenate",
    "input_transpose": "permute", "conv1": "conv1", "gn1": "gn1", "gelu1": "gelu1",
    "conv2": "conv2", "gn2": "gn2", "gelu2": "gelu2", "conv3": "conv3",
    "gn3": "gn3", "gelu3": "gelu3", "pool": "global_average_pooling1d",
    "dense": "shared_dense", "gelu_shared": "gelu_shared",
    "activity_uci_har": "activity_uci_har", "activity_pamap2": "activity_pamap2",
    "sleep": "sleep", "heart_rate": "heart_rate",
}


def _sample_calibration(model, count):
    samples = []
    rng = np.random.default_rng(20261209)
    datasets = ("uci_har", "pamap2", "bidsleep", "ppg_dalia", "wesad")
    dataset_counts = [count // len(datasets) + (i < count % len(datasets)) for i in range(len(datasets))]
    for dataset, dataset_count in zip(datasets, dataset_counts):
        paths = [p for p in _shards("train") if p.parents[2].name == dataset]
        grouped = {}
        for path in paths:
            grouped.setdefault(path.parents[0].name, []).append(path)
        participants = sorted(grouped)
        quotas = {pid: dataset_count // max(1, len(participants)) for pid in participants}
        for participant in participants[:dataset_count % max(1, len(participants))]:
            quotas[participant] += 1
        for participant, quota in quotas.items():
            remaining = quota
            files = list(grouped[participant])
            rng.shuffle(files)
            for path in files:
                if remaining <= 0:
                    break
                with np.load(path, allow_pickle=False) as d:
                    n = min(remaining, len(d["signal"]))
                    ids = rng.choice(len(d["signal"]), n, replace=False)
                    mask = np.unpackbits(d["valid_mask_packed"][ids], axis=1, count=2560).reshape(-1, 10, 256)
                    samples.extend((d["signal"][i].astype(np.float32), mask[j].astype(np.float32))
                                   for j, i in enumerate(ids))
                    remaining -= n
        if len(samples) >= count:
            break
    if not samples:
        raise RuntimeError("No train participant shards available for calibration")
    ids = rng.choice(len(samples), min(count, len(samples)), replace=False)
    return [(samples[i][0][None], samples[i][1][None]) for i in ids]


def calibrate_ranges(model, count):
    probe = tf.keras.Model(model.inputs,
                           [model.get_layer(name).output for name in FEATURE_LAYER_NAMES.values()])
    samples = _sample_calibration(model, count)
    values = [[] for _ in FEATURE_LAYER_NAMES]
    for signal, valid_scaled in samples:
        outputs = probe([signal, valid_scaled], training=False)
        for slot, value in enumerate(outputs):
            values[slot].append(np.asarray(value.numpy()).reshape(-1))
    ranges = {}
    for (key, _), batches in zip(FEATURE_LAYER_NAMES.items(), values):
        data = np.concatenate(batches)
        ranges[key] = max(float(np.percentile(np.abs(data), 99.95)), 1e-5)
    RANGE_PATH.write_text(json.dumps({"calibration_split": "train", "window_count": len(samples),
                                      "ranges_abs_symmetric": ranges}, indent=2) + "\n", encoding="utf-8")
    return ranges


def _load_task_shards(split, dataset):
    paths = sorted(p for p in _shards(split) if p.parents[2].name == dataset)
    return paths


def _arrays(path):
    with np.load(path, allow_pickle=False) as d:
        n = len(d["signal"])
        signal = d["signal"].astype(np.float32)
        valid = np.unpackbits(d["valid_mask_packed"], axis=1, count=2560).reshape(n, 10, 256).astype(np.float32)
        if "activity_task" in d:
            act_task = d["activity_task"].astype(str)
        else:
            act_task = np.full(n, "", dtype="U16")
        return {"signal": signal, "valid": valid, "activity": d["activity"].copy(),
                "activity_task": act_task, "sleep": d["sleep"].copy(),
                "sleep_mask": d["sleep_mask"].astype(bool),
                "heart_rate": d["heart_rate"].astype(np.float32),
                "heart_rate_mask": d["heart_rate_mask"].astype(bool)}


def _task_loss(outputs, dataset, data, ids):
    if dataset == "uci_har":
        logits, labels = outputs[0], tf.convert_to_tensor(data["activity"][ids], tf.int32)
        return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits))
    if dataset == "pamap2":
        logits, labels = outputs[1], tf.convert_to_tensor(data["activity"][ids], tf.int32)
        return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits))
    if dataset == "bidsleep":
        logits, labels = outputs[2], tf.convert_to_tensor(data["sleep"][ids], tf.int32)
        return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits))
    pred = tf.reshape(outputs[3], [-1])
    target = tf.convert_to_tensor(data["heart_rate"][ids], tf.float32)
    return tf.reduce_mean(tf.keras.losses.huber(target, pred, delta=1.0))


def _choose(paths, dataset, max_windows, seed):
    rng = np.random.default_rng(seed)
    if len(paths) == 0:
        return []
    per_file = max(1, max_windows // len(paths))
    selected = []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            count = len(d["signal"])
            if dataset == "bidsleep":
                eligible = np.flatnonzero(d["sleep_mask"].astype(bool))
            elif dataset == "ppg_dalia":
                eligible = np.flatnonzero(d["heart_rate_mask"].astype(bool))
            else:
                eligible = np.arange(count)
            n = min(per_file, len(eligible))
            if n:
                selected.append((path, rng.choice(eligible, n, replace=False)))
    return selected


def _evaluate(model, max_windows, seed):
    totals = {d: [0.0, 0] for d in DATASETS}
    for d in DATASETS:
        paths = _load_task_shards("validation", d)
        for path, ids in _choose(paths, d, max_windows // len(DATASETS), seed + len(d)):
            data = _arrays(path)
            for start in range(0, len(ids), 128):
                batch_ids = ids[start:start + 128]
                result = model([data["signal"][batch_ids], data["valid"][batch_ids]], training=False)
                loss = _task_loss(result, d, data, batch_ids)
                totals[d][0] += float(loss.numpy()) * len(batch_ids)
                totals[d][1] += len(batch_ids)
    return {d: totals[d][0] / max(1, totals[d][1]) for d in DATASETS}


def run(max_windows=20000, batch_size=128, calibration_count=512, seed=20261209):
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    _, state = load_state(HERE / "checkpoints" / "slip_multitask_distilled.pt")
    float_model = make_model(state)
    ranges = calibrate_ranges(float_model, calibration_count)
    model = make_model(state, ranges)
    optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
    initial_validation = _evaluate(model, max_windows, seed)
    rng = np.random.default_rng(seed)
    train_data = {d: _choose(_load_task_shards("train", d), d, max_windows // len(DATASETS), seed + i)
                  for i, d in enumerate(DATASETS)}
    steps = 0
    losses = []
    started = time.perf_counter()
    for dataset in DATASETS:
        for path, chosen in train_data[dataset]:
            data = _arrays(path)
            rng.shuffle(chosen)
            for begin in range(0, len(chosen), batch_size):
                ids = chosen[begin:begin + batch_size]
                with tf.GradientTape() as tape:
                    outputs = model([data["signal"][ids], data["valid"][ids]], training=True)
                    loss = _task_loss(outputs, dataset, data, ids)
                gradients = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                losses.append(float(loss.numpy()))
                steps += 1
            del data
    train_seconds = time.perf_counter() - started
    validation = _evaluate(model, max_windows, seed)
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(WEIGHTS_PATH)
    report = {"source_checkpoint": str(HERE / "checkpoints" / "slip_multitask_distilled.pt"),
              "qat_weights": str(WEIGHTS_PATH), "train_split_only": True,
              "calibration_window_count": calibration_count, "calibration_split": "train",
              "training_window_limit": max_windows, "training_split": "train",
              "epochs": 1, "steps": steps, "batch_size": batch_size,
              "training_seconds": train_seconds, "mean_training_loss": float(np.mean(losses)),
              "validation_sample_limit": max_windows, "validation_loss_before": initial_validation,
              "validation_loss_after": validation,
              "qat_selected_by_validation": sum(validation.values()) <= sum(initial_validation.values()),
              "activation_ranges": str(RANGE_PATH)}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-windows", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    print(json.dumps(run(args.max_windows, args.batch_size, args.calibration_count, args.seed), indent=2))
