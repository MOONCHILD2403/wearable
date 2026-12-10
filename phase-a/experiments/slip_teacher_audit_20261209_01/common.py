"""Streaming helpers for the frozen-SLIP audit probes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PHASE_A = ROOT / "phase-a"
CACHE = ROOT / "cache" / "slip_emb"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(PHASE_A))


def shard_paths(dataset: str, split: str) -> list[Path]:
    paths = sorted((CACHE / dataset / split).glob("*" + "/shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No cached embeddings for {dataset}/{split}")
    return paths


def task_rows(path: Path, task: str):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        n = len(data["teacher_embedding"])
        if task in ("uci_har", "pamap2"):
            take = (data["activity_task"] == task) & (data["activity"] >= 0)
            y = data["activity"].astype(np.int64, copy=False)
        elif task == "sleep":
            take = (data["sleep_mask"] > 0) & (data["sleep"] >= 0)
            y = data["sleep"].astype(np.int64, copy=False)
        elif task == "heart_rate":
            take = (data["heart_rate_mask"] > 0) & np.isfinite(data["heart_rate"])
            y = data["heart_rate"].astype(np.float32, copy=False)
        else:
            raise ValueError(task)
        indices = np.flatnonzero(take)
        x = data["teacher_embedding"][indices].astype(np.float32, copy=False)
        ids = np.asarray(meta["window_id"], dtype=str)[indices]
        participants = np.full(len(indices), meta["participant_id"], dtype=str)
        return x, y[indices], ids, participants


def valid_rows(paths: list[Path], task: str):
    for path in paths:
        yield (*task_rows(path, task), path)


def fit_scaler(paths: list[Path], task: str) -> tuple[np.ndarray, np.ndarray, int]:
    total = np.zeros(640, dtype=np.float64)
    squares = np.zeros(640, dtype=np.float64)
    count = 0
    for x, _, _, _, _ in valid_rows(paths, task):
        if not len(x):
            continue
        total += x.sum(axis=0, dtype=np.float64)
        squares += np.square(x, dtype=np.float64).sum(axis=0)
        count += len(x)
    if count == 0:
        raise ValueError(f"No labeled rows for task {task}")
    mean = total / count
    scale = np.sqrt(np.maximum(squares / count - mean * mean, 1e-8))
    return mean.astype(np.float32), scale.astype(np.float32), count


def fit_target_scaler(paths: list[Path], task: str) -> tuple[float, float]:
    total = total_sq = 0.0
    count = 0
    for _, y, _, _, _ in valid_rows(paths, task):
        total += float(y.sum(dtype=np.float64))
        total_sq += float(np.square(y, dtype=np.float64).sum())
        count += len(y)
    mean = total / count
    scale = max(float(np.sqrt(max(total_sq / count - mean * mean, 1e-8))), 1e-6)
    return mean, scale


def classification_metrics(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    nclass = len(classes)
    matrix = np.zeros((nclass, nclass), dtype=np.int64)
    for a, b in zip(y, pred):
        if 0 <= int(a) < nclass and 0 <= int(b) < nclass:
            matrix[int(a), int(b)] += 1
    per_class = []
    f1s = []
    for i, name in enumerate(classes):
        tp = int(matrix[i, i]); support = int(matrix[i].sum())
        predicted = int(matrix[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class": name, "precision": precision, "recall": recall, "f1": f1, "support": support})
        f1s.append(f1)
    return {"samples": int(len(y)), "accuracy": float(np.mean(y == pred)) if len(y) else None,
            "macro_f1": float(np.mean(f1s)), "per_class": per_class,
            "confusion_matrix": matrix.tolist()}


def by_participant(y: np.ndarray, pred: np.ndarray, participants: np.ndarray,
                   classes: list[str]) -> dict:
    out = {}
    for participant in sorted(set(participants.tolist())):
        mask = participants == participant
        out[str(participant)] = classification_metrics(y[mask], pred[mask], classes)
    return out


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    error = pred.astype(np.float64) - y.astype(np.float64)
    corr = float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 and np.std(y) and np.std(pred) else None
    return {"samples": int(len(y)), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error * error))), "correlation": corr}


def regression_by_participant(y: np.ndarray, pred: np.ndarray, participants: np.ndarray) -> dict:
    out = {}
    for participant in sorted(set(participants.tolist())):
        mask = participants == participant
        out[str(participant)] = regression_metrics(y[mask], pred[mask])
    return out
