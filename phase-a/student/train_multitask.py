"""Train matched supervised-only and SLIP-representation-distilled students."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
PHASE_A = HERE.parent
ROOT = PHASE_A.parent
sys.path.insert(0, str(HERE))
from distillation_losses import masked_multitask_loss, representation_distillation_loss
from multitask_model import MultitaskWearableStudent, model_parameter_count
sys.path.insert(0, str(PHASE_A))
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES

CACHE = ROOT / "cache" / "slip_emb"
OUT = HERE / "checkpoints"
ARTIFACTS = PHASE_A / "artifacts"
ACTIVITY_CLASSES = {"uci_har": 6, "pamap2": len(PAMAP2_ACTIVITIES)}
SEED = 2026


def _load(path: Path) -> dict[str, torch.Tensor | list[str]]:
    with np.load(path, allow_pickle=False) as data:
        n = len(data["signal"])
        mask = np.unpackbits(data["valid_mask_packed"], axis=1, count=10 * 256).reshape(n, 10, 256)
        task = data["activity_task"].astype(str)
        labels = {"activity_uci_har": torch.from_numpy(data["activity"].copy()),
                  "activity_pamap2": torch.from_numpy(data["activity"].copy())}
        labels["activity_uci_har_mask"] = torch.from_numpy((task == "uci_har").astype(np.uint8))
        labels["activity_pamap2_mask"] = torch.from_numpy((task == "pamap2").astype(np.uint8))
        labels["sleep"] = torch.from_numpy(data["sleep"].copy())
        labels["sleep_mask"] = torch.from_numpy(data["sleep_mask"].copy())
        labels["heart_rate"] = torch.from_numpy(data["heart_rate"].astype(np.float32))
        labels["heart_rate_mask"] = torch.from_numpy(data["heart_rate_mask"].copy())
        return {"signal": torch.from_numpy(data["signal"].astype(np.float32)),
                "valid": torch.from_numpy(mask.astype(np.float32)),
                "teacher": torch.from_numpy(data["teacher_embedding"].astype(np.float32)),
                "targets": labels}


def _shards(split: str) -> list[Path]:
    files = list(CACHE.glob(f"*/{split}/*/shard_*.npz"))
    if not files:
        raise FileNotFoundError(f"No {split} shards at {CACHE}; finish streaming extraction first")
    return files


def _batches(paths: list[Path], batch_size: int, shuffle: bool, seed: int):
    order = paths.copy()
    if shuffle:
        random.Random(seed).shuffle(order)
    for path in order:
        d = _load(path)
        n = len(d["signal"])
        indices = np.arange(n)
        if shuffle:
            stable = int.from_bytes(hashlib.sha256(path.as_posix().encode()).digest()[:4], "little")
            np.random.default_rng(seed + stable).shuffle(indices)
        for begin in range(0, n, batch_size):
            ids = torch.from_numpy(indices[begin:begin + batch_size].copy()).long()
            yield {"signal": d["signal"][ids], "valid": d["valid"][ids],
                   "teacher": d["teacher"][ids],
                   "targets": {k: v[ids] for k, v in d["targets"].items()}}


def _make_model() -> MultitaskWearableStudent:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    return MultitaskWearableStudent(ACTIVITY_CLASSES)


def _run_epoch(model, paths, optimizer, distilled, batch_size, shuffle, seed):
    train = optimizer is not None
    model.train(train)
    totals = {"batches": 0, "supervised_loss": 0.0, "distillation_loss": 0.0, "loss": 0.0}
    device = torch.device("cpu")
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in _batches(paths, batch_size, shuffle, seed):
            out = model(batch["signal"].to(device), batch["valid"].to(device))
            supervised, _ = masked_multitask_loss(out, batch["targets"])
            if distilled:
                kd, _ = representation_distillation_loss(out["projection"], batch["teacher"])
            else:
                kd = out["projection"].sum() * 0.0
            loss = supervised + (0.5 * kd if distilled else 0.0)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            totals["batches"] += 1
            totals["supervised_loss"] += float(supervised.detach())
            totals["distillation_loss"] += float(kd.detach())
            totals["loss"] += float(loss.detach())
    batches = max(1, totals["batches"])
    return {k: (v / batches if k.endswith("loss") else v) for k, v in totals.items()}


def train_variant(name: str, epochs: int, batch_size: int, distilled: bool) -> dict:
    train_paths, val_paths = _shards("train"), _shards("validation")
    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    best_val = float("inf")
    history = []
    started = time.perf_counter()
    peak = psutil.Process().memory_info().rss
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / f"slip_multitask_{name}.pt"
    for epoch in range(epochs):
        train_metrics = _run_epoch(model, train_paths, optimizer, distilled, batch_size, True, SEED + epoch)
        val_metrics = _run_epoch(model, val_paths, None, distilled, batch_size, False, SEED)
        history.append({"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics})
        peak = max(peak, getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss))
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save({"state_dict": model.state_dict(), "seed": SEED,
                        "activity_classes": ACTIVITY_CLASSES, "epoch": epoch + 1,
                        "distilled": distilled}, model_path)
    seconds = time.perf_counter() - started
    report = {"name": name, "distilled": distilled, "epochs": epochs, "batch_size": batch_size,
              "training_seconds": seconds, "peak_working_set_bytes": peak,
              "parameter_count": model_parameter_count(model), "checkpoint": str(model_path),
              "checkpoint_size_bytes": model_path.stat().st_size, "history": history}
    del model, optimizer
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    report = {"seed": SEED, "device": "cpu", "torch_version": torch.__version__,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "variants": []}
    report["variants"].append(train_variant("supervised", args.epochs, args.batch_size, False))
    report["variants"].append(train_variant("distilled", args.epochs, args.batch_size, True))
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    target = ARTIFACTS / "slip_distillation_training.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
