"""Train streaming 640-D linear probes and evaluate selected checkpoints."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn

from common import (OUT, by_participant, classification_metrics, fit_scaler,
                    fit_target_scaler, regression_by_participant, regression_metrics,
                    shard_paths, task_rows)

PHASE_A = OUT.parents[1]
sys.path.insert(0, str(PHASE_A))
from preprocessing.bidsleep_adapter import BIDSLEEP_LABELS
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES
from student.config import ACTIVITY_CLASSES

SEED = 42
MAX_EPOCHS = 12
PATIENCE = 3
BATCH_SIZE = 2048
TASKS = {
    "uci_har": [*ACTIVITY_CLASSES],
    "pamap2": [PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)],
    "sleep": [name for code, name in sorted(BIDSLEEP_LABELS.items()) if code in range(5)],
    "heart_rate": None,
}


def _batches(paths, task, mean, scale, target_mean, target_scale, shuffle, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths)) if shuffle else np.arange(len(paths))
    x_buf, y_buf = [], []
    for i in order:
        x, y, _, _ = task_rows(paths[int(i)], task)
        if not len(x):
            continue
        if shuffle:
            idx = rng.permutation(len(x))
            x, y = x[idx], y[idx]
        x_buf.append(((x - mean) / scale).astype(np.float32, copy=False))
        if task == "heart_rate":
            y_buf.append(((y - target_mean) / target_scale).astype(np.float32, copy=False))
        else:
            y_buf.append(y.astype(np.int64, copy=False))
        total = sum(len(part) for part in x_buf)
        while total >= BATCH_SIZE:
            xs = np.concatenate(x_buf, axis=0)
            ys = np.concatenate(y_buf, axis=0)
            yield xs[:BATCH_SIZE], ys[:BATCH_SIZE]
            x_buf = [xs[BATCH_SIZE:]] if total > BATCH_SIZE else []
            y_buf = [ys[BATCH_SIZE:]] if total > BATCH_SIZE else []
            total -= BATCH_SIZE
    if x_buf:
        yield np.concatenate(x_buf, axis=0), np.concatenate(y_buf, axis=0)


@torch.no_grad()
def _evaluate(model, paths, task, mean, scale, target_mean, target_scale, classes):
    ys, preds, participants, ids = [], [], [], []
    probs = []
    model.eval()
    for path in paths:
        x, y, sample_ids, participant = task_rows(path, task)
        if not len(x):
            continue
        xt = torch.from_numpy(((x - mean) / scale).astype(np.float32, copy=False))
        output = model(xt)
        if task == "heart_rate":
            pred = output.squeeze(1).cpu().numpy() * target_scale + target_mean
        else:
            probability = torch.softmax(output, dim=1).cpu().numpy()
            pred = probability.argmax(axis=1)
            probs.append(probability)
        ys.append(y); preds.append(pred); participants.append(participant); ids.append(sample_ids)
    y = np.concatenate(ys); pred = np.concatenate(preds)
    participant = np.concatenate(participants); sample_ids = np.concatenate(ids)
    if task == "heart_rate":
        return {"metrics": regression_metrics(y, pred),
                "per_participant": regression_by_participant(y, pred, participant),
                "y": y, "pred": pred, "participant": participant, "sample_id": sample_ids}
    return {"metrics": classification_metrics(y, pred, classes),
            "per_participant": by_participant(y, pred, participant, classes),
            "y": y, "pred": pred, "participant": participant, "sample_id": sample_ids,
            "probabilities": np.concatenate(probs)}


def run_task(task: str, classes):
    started = time.perf_counter()
    dataset = {"sleep": "bidsleep", "heart_rate": "ppg_dalia"}.get(task, task)
    train_paths = shard_paths(dataset, "train")
    val_paths = shard_paths(dataset, "validation")
    test_paths = shard_paths(dataset, "test")
    mean, scale, train_count = fit_scaler(train_paths, task)
    if task == "heart_rate":
        target_mean, target_scale = fit_target_scaler(train_paths, task)
        out_dim = 1
    else:
        target_mean, target_scale = 0.0, 1.0
        out_dim = len(classes)
    torch.manual_seed(SEED)
    model = nn.Linear(640, out_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1.0e-4)
    best_metric = float("inf") if task == "heart_rate" else -float("inf")
    best_epoch = 0
    best_state = None
    patience = 0
    history = []
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    for epoch in range(MAX_EPOCHS):
        model.train()
        loss_sum = 0.0; samples = 0
        for xb, yb in _batches(train_paths, task, mean, scale, target_mean, target_scale,
                               True, SEED + epoch):
            xt = torch.from_numpy(xb)
            yt = torch.from_numpy(yb)
            optimizer.zero_grad(set_to_none=True)
            output = model(xt)
            loss = (torch.nn.functional.smooth_l1_loss(output.squeeze(1), yt)
                    if task == "heart_rate" else torch.nn.functional.cross_entropy(output, yt))
            loss.backward(); optimizer.step()
            loss_sum += float(loss.detach()) * len(yb); samples += len(yb)
        val = _evaluate(model, val_paths, task, mean, scale, target_mean, target_scale, classes)
        metric = val["metrics"]["mae"] if task == "heart_rate" else val["metrics"]["macro_f1"]
        improved = metric < best_metric if task == "heart_rate" else metric > best_metric
        if improved:
            best_metric = metric; best_epoch = epoch + 1; patience = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, OUT / f"slip_linear_probe_{task}_best.pt")
        else:
            patience += 1
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / max(samples, 1),
                        "validation": val["metrics"], "selected": improved})
        peak_rss = max(peak_rss, process.memory_info().rss)
        if patience >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"No validation checkpoint selected for {task}")
    model.load_state_dict(best_state)
    selected_val = _evaluate(model, val_paths, task, mean, scale, target_mean, target_scale, classes)
    selected_test = _evaluate(model, test_paths, task, mean, scale, target_mean, target_scale, classes)
    result = {"task": task, "dataset": dataset, "linear_parameters": int(sum(p.numel() for p in model.parameters())),
              "input_dim": 640, "feature_standardization": "train-participant embeddings only",
              "target_standardization": {"fit": "training participants only", "mean": target_mean, "scale": target_scale} if task == "heart_rate" else None,
              "split_participants": {s: sorted({p.parent.name for p in shard_paths(dataset, s)}) for s in ("train", "validation", "test")},
              "train_labeled_windows": train_count, "validation_metrics": selected_val["metrics"],
              "validation_per_participant": selected_val["per_participant"],
              "selected_epoch": best_epoch, "epochs_run": len(history), "history": history,
              "test_metrics": selected_test["metrics"], "test_per_participant": selected_test["per_participant"],
              "elapsed_seconds": time.perf_counter() - started, "peak_rss_bytes_observed": peak_rss,
              "checkpoint": str(OUT / f"slip_linear_probe_{task}_best.pt"),
              "test_sample_ids": selected_test["sample_id"].tolist()}
    pred_payload = {"sample_id": selected_test["sample_id"], "participant_id": selected_test["participant"],
                    "label": selected_test["y"], "prediction": selected_test["pred"]}
    if task != "heart_rate":
        pred_payload["probabilities"] = selected_test["probabilities"].astype(np.float32)
    np.savez_compressed(OUT / f"slip_linear_probe_{task}_test_predictions.npz", **pred_payload)
    return result


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    metrics_path = OUT / "teacher_linear_probe_metrics.json"
    if metrics_path.exists():
        results = json.loads(metrics_path.read_text(encoding="utf-8"))["tasks"]
        if set(TASKS).issubset(results):
            raise FileExistsError("All linear probes are already complete; use a new run_id to repeat")
    else:
        results = {}
    for task, classes in TASKS.items():
        if task not in results:
            results[task] = run_task(task, classes)
        metrics_path.write_text(
            json.dumps({"seed": SEED, "selection": "validation macro-F1 (classification) / MAE (HR)",
                        "device": "CPU", "batch_size": BATCH_SIZE, "tasks": results}, indent=2) + "\n",
            encoding="utf-8")
        print(task, "validation", json.dumps(results[task]["validation_metrics"]),
              "test", json.dumps(results[task]["test_metrics"]),
              "seconds", results[task]["elapsed_seconds"])


if __name__ == "__main__":
    main()
