"""Evaluate matched multitask students on identical held-out participant shards."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import psutil
import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic

HERE = Path(__file__).resolve().parent
PHASE_A = HERE.parent
ROOT = PHASE_A.parent
sys.path.insert(0, str(HERE))
from multitask_model import MultitaskWearableStudent, model_parameter_count
from train_multitask import _load, _shards, ACTIVITY_CLASSES
sys.path.insert(0, str(PHASE_A))
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES

OUT = HERE / "checkpoints"
ARTIFACT = PHASE_A / "artifacts" / "slip_distillation_report.json"
ARTIFACT_MD = PHASE_A / "artifacts" / "slip_distillation_report.md"
TEACHER_PARAMETERS = 123_220_736
TEACHER_FULL_UNIQUE_PARAMETERS = 401_585_793
ACTIVITY_NAMES = {
    "uci_har": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"],
    "pamap2": [PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)],
}
SLEEP_NAMES = ["WAKE", "N1", "N2", "N3", "REM"]


def _classification(target, prediction, names) -> dict:
    n = len(names)
    matrix = np.zeros((n, n), dtype=np.int64)
    for actual, predicted in zip(target, prediction):
        if 0 <= int(actual) < n and 0 <= int(predicted) < n:
            matrix[int(actual), int(predicted)] += 1
    precision, recall, f1 = [], [], []
    for i in range(n):
        tp = int(matrix[i, i]); fp = int(matrix[:, i].sum() - tp); fn = int(matrix[i, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        precision.append(p); recall.append(r); f1.append(2*p*r/(p+r) if p+r else 0.0)
    total = int(matrix.sum())
    return {"samples": total, "accuracy": float(np.trace(matrix) / total) if total else None,
            "macro_f1": float(np.mean(f1)),
            "per_class": {name: {"precision": precision[i], "recall": recall[i], "f1": f1[i],
                                  "support": int(matrix[i].sum())} for i, name in enumerate(names)},
            "confusion_matrix": matrix.tolist()}


def _evaluate_model(model, paths: list[Path], batch_size: int = 128) -> dict:
    results = {"activity": {key: {"y": [], "p": []} for key in ACTIVITY_CLASSES},
               "sleep": {"y": [], "p": []}, "heart_rate": {"y": [], "p": [], "by_dataset": {}}}
    latency_ms = None
    model.eval()
    with torch.no_grad():
        for path in paths:
            dataset = path.parent.parent.parent.name
            data = _load(path)
            n = len(data["signal"])
            if latency_ms is None and n:
                signal, valid = data["signal"][:1], data["valid"][:1]
                for _ in range(5): model(signal, valid)
                start = time.perf_counter()
                for _ in range(50): model(signal, valid)
                latency_ms = (time.perf_counter() - start) * 1000 / 50
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                out = model(data["signal"][start:end], data["valid"][start:end])
                target = data["targets"]
                for task in ACTIVITY_CLASSES:
                    mask = target[f"activity_{task}_mask"][start:end].bool().numpy()
                    if mask.any():
                        y = target[f"activity_{task}"][start:end].numpy()[mask]
                        p = out["activity"][task].argmax(-1).numpy()[mask]
                        results["activity"][task]["y"].extend(y.tolist())
                        results["activity"][task]["p"].extend(p.tolist())
                mask = target["sleep_mask"][start:end].bool().numpy()
                if mask.any():
                    results["sleep"]["y"].extend(target["sleep"][start:end].numpy()[mask].tolist())
                    results["sleep"]["p"].extend(out["sleep"].argmax(-1).numpy()[mask].tolist())
                mask = target["heart_rate_mask"][start:end].bool().numpy()
                if mask.any():
                    y = target["heart_rate"][start:end].numpy()[mask].tolist()
                    p = out["heart_rate"].numpy()[mask].tolist()
                    results["heart_rate"]["y"].extend(y)
                    results["heart_rate"]["p"].extend(p)
                    by_dataset = results["heart_rate"]["by_dataset"].setdefault(dataset, {"y": [], "p": []})
                    by_dataset["y"].extend(y)
                    by_dataset["p"].extend(p)
    report = {"activity": {}, "sleep": None, "heart_rate": None,
              "single_window_latency_ms_cpu": latency_ms}
    for task, values in results["activity"].items():
        if values["y"]:
            report["activity"][task] = _classification(values["y"], values["p"], ACTIVITY_NAMES[task])
    if results["sleep"]["y"]:
        report["sleep"] = _classification(results["sleep"]["y"], results["sleep"]["p"], SLEEP_NAMES)
    if results["heart_rate"]["y"]:
        y, p = np.asarray(results["heart_rate"]["y"]), np.asarray(results["heart_rate"]["p"])
        error = p-y
        report["heart_rate"] = {"samples": int(len(y)), "mae_bpm": float(np.mean(np.abs(error))),
                                "rmse_bpm": float(np.sqrt(np.mean(error**2))), "by_dataset": {}}
        for dataset, grouped in results["heart_rate"]["by_dataset"].items():
            actual, predicted = np.asarray(grouped["y"]), np.asarray(grouped["p"])
            error = predicted - actual
            report["heart_rate"]["by_dataset"][dataset] = {
                "samples": int(len(actual)), "mae_bpm": float(np.mean(np.abs(error))),
                "rmse_bpm": float(np.sqrt(np.mean(error**2))),
            }
    return report


def _load_student(kind: str) -> MultitaskWearableStudent:
    model = MultitaskWearableStudent(ACTIVITY_CLASSES)
    saved = torch.load(OUT / f"slip_multitask_{kind}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model


def run() -> dict:
    test_paths = _shards("test")
    cache_report = json.loads((PHASE_A / "artifacts" / "slip_teacher_cache_report.json").read_text(encoding="utf-8"))
    train_report = json.loads((PHASE_A / "artifacts" / "slip_distillation_training.json").read_text(encoding="utf-8"))
    extraction_seconds = (datetime.strptime(cache_report["finished_utc"], "%Y-%m-%dT%H:%M:%SZ") -
                         datetime.strptime(cache_report["started_utc"], "%Y-%m-%dT%H:%M:%SZ")).total_seconds()
    report = {"held_out_split": "test", "participant_manifests": str(PHASE_A / "artifacts" / "participant_split_manifests.json"),
              "teacher_parameter_count_sensor_path": TEACHER_PARAMETERS,
              "teacher_full_unique_parameter_count": TEACHER_FULL_UNIQUE_PARAMETERS, "variants": {},
              "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss)}
    for kind in ("supervised", "distilled"):
        model = _load_student(kind)
        fp32_file = OUT / f"slip_multitask_{kind}.pt"
        report["variants"][kind] = {
            "parameter_count": model_parameter_count(model),
            "fp32_model_file_size_bytes": fp32_file.stat().st_size,
            "test_metrics": _evaluate_model(model, test_paths),
        }
        try:
            quantized = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
            quant_path = OUT / f"slip_multitask_{kind}_dynamic_int8.pt"
            torch.save({"state_dict": quantized.state_dict(), "quantized_modules": "nn.Linear only",
                        "non_quantized_modules": ["Conv1d", "GroupNorm"]}, quant_path)
            report["variants"][kind]["dynamic_int8_supported_linear_export_bytes"] = quant_path.stat().st_size
            report["variants"][kind]["dynamic_int8_scope"] = "PyTorch dynamic INT8 for Linear layers; Conv1d/GroupNorm remain FP32"
            del quantized
        except Exception as exc:
            report["variants"][kind]["dynamic_int8_error"] = f"{type(exc).__name__}: {exc}"
        del model
    report["peak_working_set_bytes"] = max(report["peak_working_set_bytes"],
        getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss))
    train_peaks = [v["peak_working_set_bytes"] for v in train_report["variants"]]
    report["resource_summary"] = {
        "teacher_extraction_seconds": extraction_seconds,
        "teacher_extraction_peak_working_set_bytes": cache_report["peak_working_set_bytes"],
        "student_training_seconds": {v["name"]: v["training_seconds"] for v in train_report["variants"]},
        "student_training_peak_working_set_bytes": max(train_peaks, default=0),
        "evaluation_peak_working_set_bytes": report["peak_working_set_bytes"],
        "overall_peak_working_set_bytes": max(
            cache_report["peak_working_set_bytes"], *train_peaks, report["peak_working_set_bytes"]
        ),
    }
    split_counts: dict[str, dict[str, int]] = {}
    manifest = json.loads((PHASE_A / "artifacts" / "participant_split_manifests.json").read_text(encoding="utf-8"))
    for dataset, entry in manifest["datasets"].items():
        split_counts[dataset] = {}
        for split, participants in entry["splits"].items():
            count = 0
            for participant in participants:
                marker = ROOT / "cache" / "slip_emb" / dataset / split / participant / "complete.json"
                if marker.exists():
                    count += int(json.loads(marker.read_text(encoding="utf-8"))["windows"])
            split_counts[dataset][split] = count
    report["split_window_counts"] = split_counts
    hr_availability: dict[str, dict[str, dict[str, int]]] = {}
    for dataset in ("ppg_dalia", "wesad"):
        hr_availability[dataset] = {}
        for split in ("train", "validation", "test"):
            total = valid = finite_masked = absent = 0
            for path in (ROOT / "cache" / "slip_emb" / dataset / split).glob("*/*.npz"):
                with np.load(path, allow_pickle=False) as data:
                    values = data["heart_rate"]
                    masks = data["heart_rate_mask"].astype(bool)
                    total += len(values)
                    valid += int(masks.sum())
                    finite_masked += int((np.isfinite(values) & ~masks).sum())
                    absent += int((~np.isfinite(values)).sum())
            hr_availability[dataset][split] = {
                "windows": total, "valid_targets": valid,
                "quality_masked_finite_reference": finite_masked,
                "missing_or_implausible": absent,
            }
    report["heart_rate_target_availability"] = hr_availability
    report["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ARTIFACT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# SLIP Distillation Controlled Evaluation", "",
             "Same held-out participant test shards were used for both variants. Activity label spaces remain dataset-specific; WESAD affect labels are excluded from clinical/event tasks.", ""]
    for kind, variant in report["variants"].items():
        int8_summary = (f"{variant['dynamic_int8_supported_linear_export_bytes']:,} bytes "
                        f"({variant['dynamic_int8_scope']})"
                        if "dynamic_int8_supported_linear_export_bytes" in variant
                        else f"unavailable ({variant.get('dynamic_int8_error', 'not produced')})")
        lines += [f"## {kind.title()}", "", f"- Parameters: {variant['parameter_count']:,}",
                  f"- FP32 checkpoint file: {variant['fp32_model_file_size_bytes']:,} bytes",
                  f"- Dynamic INT8 Linear export: {int8_summary}",
                  f"- Single-window CPU latency: {variant['test_metrics']['single_window_latency_ms_cpu']:.4f} ms", ""]
        for dataset, metrics in variant["test_metrics"]["activity"].items():
            lines.append(f"- Activity ({dataset}): accuracy {metrics['accuracy']:.4f}; macro-F1 {metrics['macro_f1']:.4f}; n={metrics['samples']:,}")
        metrics = variant["test_metrics"]["sleep"]
        if metrics: lines.append(f"- Sleep: accuracy {metrics['accuracy']:.4f}; macro-F1 {metrics['macro_f1']:.4f}; n={metrics['samples']:,}")
        metrics = variant["test_metrics"]["heart_rate"]
        if metrics:
            for dataset, values in metrics["by_dataset"].items():
                lines.append(f"- HR ({dataset}): MAE {values['mae_bpm']:.3f} bpm; RMSE {values['rmse_bpm']:.3f} bpm; n={values['samples']:,}")
        lines.append("")
    resources = report["resource_summary"]
    lines += [f"Teacher sensor-path parameters: {TEACHER_PARAMETERS:,}; complete teacher unique parameters: {TEACHER_FULL_UNIQUE_PARAMETERS:,}.",
              f"Teacher extraction: {resources['teacher_extraction_seconds'] / 3600:.2f} hours; peak working set {resources['teacher_extraction_peak_working_set_bytes']:,} bytes.",
              f"Student training: supervised {resources['student_training_seconds']['supervised']:.2f}s; distilled {resources['student_training_seconds']['distilled']:.2f}s.",
              f"Overall peak process working set: {resources['overall_peak_working_set_bytes']:,} bytes.",
              "Quantized export is dynamic INT8 for Linear layers only; convolution and normalization parameters remain FP32.", ""]
    lines += ["## Cached windows by split", "", "| Dataset | Train | Validation | Test |", "|---|---:|---:|---:|"]
    for dataset, counts in split_counts.items():
        lines.append(f"| {dataset} | {counts['train']:,} | {counts['validation']:,} | {counts['test']:,} |")
    lines.append("")
    lines += ["## HR target availability", "", "| Dataset | Split | Windows | Valid targets | Finite but quality-masked | Missing/implausible |", "|---|---|---:|---:|---:|---:|"]
    for dataset, splits in hr_availability.items():
        for split, counts in splits.items():
            lines.append(f"| {dataset} | {split} | {counts['windows']:,} | {counts['valid_targets']:,} | {counts['quality_masked_finite_reference']:,} | {counts['missing_or_implausible']:,} |")
    lines += ["", "WESAD ECG-derived HR estimates failed the adapter quality threshold for all windows in these cached splits; they remain masked and were excluded from HR loss and metrics. PPG-DaLiA was the only dataset with valid held-out HR targets.", ""]
    ARTIFACT_MD.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
