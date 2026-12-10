"""Participant-isolated, resumable SLIP feature cache for the five local datasets.

Cache preprocessing uses the same fixed 32-sample SLIP patch size everywhere.
Signals are aligned to a 256-point within-window grid. Invalid or absent readings
remain represented by a packed validity mask; they are never marked as valid zeros.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from types import SimpleNamespace
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import psutil
import torch
from safetensors import safe_open

PHASE_A = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PHASE_A.parent
sys.path.insert(0, str(PHASE_A))

from preprocessing.bidsleep_adapter import BIDSleepAdapter, BIDSLEEP_LABELS
from preprocessing.dataset_sources import load_dataset_sources
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES, Pamap2Adapter
from preprocessing.ppg_dalia_adapter import PpgDaliaAdapter
from preprocessing.uci_har_adapter import UCI_HAR_ACTIVITIES, UciHarAdapter
from preprocessing.wesad_adapter import WesadAdapter
from src.sensor_schema import DataQuality, SensorSchema
from slip_teacher_smoke import FrozenSlipSensorPath, MODEL_DIR, PATCH_SIZE

MANIFEST = PHASE_A / "artifacts" / "participant_split_manifests.json"
SCHEMA_PATH = PHASE_A / "config" / "sensor_schema.yaml"
CACHE_ROOT = PROJECT_ROOT / "cache" / "slip_emb"
PREPROCESSING_VERSION = "aligned10x256-validmask-v1"
CANONICAL_CHANNELS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
                      "ppg", "eda", "temperature", "heart_rate_bpm"]
CHANNEL_RANGES = {"accelerometer": (0, 3), "gyroscope": (3, 6), "ppg": (6, 7),
                  "bvp": (6, 7), "eda": (7, 8), "temperature": (8, 9),
                  "heart_rate": (9, 10)}
GRID_SIZE = 256
BATCH_SIZE = 8


def load_teacher() -> torch.nn.Module:
    sys.path.insert(0, str(MODEL_DIR))
    import modeling_slip as architecture
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    model = FrozenSlipSensorPath(architecture, config)
    prefixes = ("sensor_encoder.", "img_attn_pool.", "img_to_latents.")
    with safe_open(str(MODEL_DIR / "model.safetensors"), framework="pt", device="cpu") as ckpt:
        selected = {k: ckpt.get_tensor(k) for k in ckpt.keys()
                    if k == "img_queries" or k.startswith(prefixes)}
    model.load_state_dict(selected, strict=True)
    del selected
    model.eval()
    # SDPA applies its functional dropout in eval unless dropout_p is zero.
    for module in model.modules():
        if hasattr(module, "attention_dropout"):
            module.attention_dropout = 0.0
        if hasattr(module, "attn_dropout"):
            module.attn_dropout = 0.0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _resample_channel(stream, channel: int, start_us: int, end_us: int,
                      grid_us: np.ndarray, gap_multiple: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(stream.data[:, channel], dtype=np.float32)
    times = np.asarray(stream.timestamps_us, dtype=np.int64)
    good = ((stream.quality_mask[:, channel] == DataQuality.VALID) &
            np.isfinite(values) & (times >= start_us) & (times < end_us))
    times, values = times[good], values[good]
    output = np.full(len(grid_us), np.nan, dtype=np.float32)
    valid = np.zeros(len(grid_us), dtype=np.bool_)
    if not len(times):
        return output, valid
    if len(times) == 1:
        closest = np.abs(grid_us - times[0]) <= (end_us - start_us) / max(GRID_SIZE, 1) * 1.5
        output[closest] = values[0]
        valid[closest] = True
        return output, valid
    differences = np.diff(times)
    nominal = float(np.median(differences[differences > 0])) if np.any(differences > 0) else 0.0
    right = np.searchsorted(times, grid_us, side="left")
    inside = (right > 0) & (right < len(times))
    left_i = np.clip(right - 1, 0, len(times) - 1)
    right_i = np.clip(right, 0, len(times) - 1)
    gap = times[right_i] - times[left_i]
    # For BIDSleep's ~0.2 Hz IHR use a 15-second maximum alignment gap;
    # for regular sensors this permits only three native intervals.
    max_gap = min(15_000_000.0, max(nominal * gap_multiple, (end_us - start_us) / GRID_SIZE * 2))
    valid = inside & (gap > 0) & (gap <= max_gap)
    if valid.any():
        lo, hi = left_i[valid], right_i[valid]
        fraction = (grid_us[valid] - times[lo]) / np.maximum(times[hi] - times[lo], 1)
        output[valid] = values[lo] + fraction.astype(np.float32) * (values[hi] - values[lo])
    exact = np.searchsorted(times, grid_us, side="left")
    exact_ok = (exact < len(times))
    exact_ok &= np.where(exact_ok, times[np.minimum(exact, len(times)-1)] == grid_us, False)
    if exact_ok.any():
        output[exact_ok] = values[exact[exact_ok]]
        valid[exact_ok] = True
    return output, valid


def encode_window(window) -> tuple[np.ndarray, np.ndarray]:
    start, end = int(window.start_time_us), int(window.end_time_us)
    if end <= start:
        end = start + 1
    grid = start + ((np.arange(GRID_SIZE, dtype=np.float64) + 0.5) * (end-start) / GRID_SIZE).astype(np.int64)
    signal = np.full((10, GRID_SIZE), np.nan, dtype=np.float32)
    mask = np.zeros((10, GRID_SIZE), dtype=np.bool_)
    for stream in window.modalities.values():
        name = stream.modality.lower()
        if name in {"ecg", "ecg_reference"}:
            continue  # reference channel only; never input leakage into HR target
        bounds = CHANNEL_RANGES.get(name)
        if bounds is None:
            continue
        lo, hi = bounds
        for source_index, channel_name in enumerate(stream.channel_names[:hi-lo]):
            dest = lo + source_index
            if dest >= hi:
                break
            values, valid = _resample_channel(stream, source_index, start, end, grid)
            signal[dest], mask[dest] = values, valid
    # BIDSleep HR is intentionally auxiliary because its source timestamps are
    # irregular. Align it against the same epoch grid while retaining its mask.
    auxiliary = window.metadata.get("auxiliary_streams", {})
    if "heart_rate" in auxiliary:
        source = auxiliary["heart_rate"]
        stream = SimpleNamespace(data=source["data"], timestamps_us=source["timestamps_us"],
                                 quality_mask=source["quality_mask"])
        values, valid = _resample_channel(stream, 0, start, end, grid)
        signal[9], mask[9] = values, valid
    # Per-window, per-channel magnitude normalization mirrors SLIP's sensor processor.
    for channel in range(len(signal)):
        valid = mask[channel]
        if valid.any():
            scale = float(np.mean(np.abs(signal[channel, valid])))
            if np.isfinite(scale) and scale > 1e-8:
                signal[channel, valid] /= scale
    return signal, mask


def _sleep_target(window) -> tuple[int, bool]:
    code = window.metadata.get("sleep_stage_code")
    valid = bool(window.metadata.get("sleep_stage_mask", False))
    if code is None:
        code = next((k for k, value in BIDSLEEP_LABELS.items() if value == window.label), None)
    # Drop UNKNOWN while retaining the native WAKE/N1/N2/N3/REM task encoding.
    return (int(code), valid and code in range(5)) if code is not None else (-1, False)


def _targets(dataset: str, window) -> dict:
    activity = -1
    activity_task = ""
    if dataset == "uci_har" and window.label in UCI_HAR_ACTIVITIES.values():
        activity_task = "uci_har"
        activity = next(k - 1 for k, v in UCI_HAR_ACTIVITIES.items() if v == window.label)
    elif dataset == "pamap2" and window.label in PAMAP2_ACTIVITIES.values():
        activity_task = "pamap2"
        activity_id = next(k for k, v in PAMAP2_ACTIVITIES.items() if v == window.label)
        activity = sorted(PAMAP2_ACTIVITIES).index(activity_id)
    sleep, sleep_valid = _sleep_target(window) if dataset == "bidsleep" else (-1, False)
    meta = window.metadata
    heart_rate = None
    heart_valid = False
    if dataset == "ppg_dalia":
        target = meta.get("target", {})
        heart_rate, heart_valid = target.get("heart_rate_bpm"), bool(target.get("heart_rate_mask", False))
    elif dataset == "wesad":
        target = meta.get("targets", {})
        heart_rate, heart_valid = target.get("heart_rate_bpm"), bool(target.get("heart_rate_mask", False))
    if heart_rate is None or not np.isfinite(heart_rate) or not 25 <= float(heart_rate) <= 240:
        heart_rate, heart_valid = np.nan, False
    return {"activity_task": activity_task, "activity": activity, "sleep": sleep,
            "sleep_mask": sleep_valid, "heart_rate": float(heart_rate),
            "heart_rate_mask": heart_valid}


def _dataset_adapters(schema: SensorSchema, sources: dict):
    return {
        "uci_har": UciHarAdapter(Path(sources["uci_har"]["root"]), schema),
        "pamap2": Pamap2Adapter(Path(sources["pamap2"]["root"]), schema),
        "wesad": WesadAdapter(Path(sources["wesad"]["root"]), schema),
        "ppg_dalia": PpgDaliaAdapter(Path(sources["ppg_dalia"]["archive"]), schema,
                                      sources["ppg_dalia"].get("internal_root", "PPG_FieldStudy")),
        "bidsleep": BIDSleepAdapter(Path(sources["bidsleep"]["root"]), schema,
                                     sources["bidsleep"].get("label_source", "expert_label"),
                                     sources["bidsleep"].get("timezone", "America/New_York"),
                                     int(sources["bidsleep"].get("epoch_seconds", 30))),
    }


def iter_participant(adapter, dataset: str, participant: str):
    if dataset == "bidsleep":
        yield from adapter.iter_participant_windows(participant)
    elif dataset == "ppg_dalia":
        # Chest ECG is an HR reference, never a teacher input; avoid copying its
        # 700 Hz stream into every wrist window during cache generation.
        yield from adapter.iter_participant_windows(participant, include_reference_ecg=False)
    elif dataset == "wesad":
        yield from adapter.iter_participant_windows(participant, include_ecg_hr_target=True)
    else:
        yield from adapter.load_participant_windows(participant)


def _manifest() -> dict:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    # Fail before any data scan if a split is missing or overlaps.
    for dataset, entry in data["datasets"].items():
        splits = entry["splits"]
        all_ids = [p for values in splits.values() for p in values]
        if len(all_ids) != len(set(all_ids)):
            raise RuntimeError(f"participant leakage in {dataset} manifest")
    return data


def _load_model() -> torch.nn.Module:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    return load_teacher()


def verify_real_batches() -> dict:
    manifest = _manifest()
    schema = SensorSchema.load_from_yaml(SCHEMA_PATH)
    sources = load_dataset_sources()
    adapters = _dataset_adapters(schema, sources)
    model = _load_model()
    report = {"patch_size": PATCH_SIZE, "preprocessing_version": PREPROCESSING_VERSION,
              "device": "cpu", "torch_version": torch.__version__, "datasets": {}}
    for dataset in ("uci_har", "pamap2", "wesad", "ppg_dalia", "bidsleep"):
        participant = sorted(manifest["datasets"][dataset]["splits"]["train"])[0]
        batch = []
        for window in iter_participant(adapters[dataset], dataset, participant):
            batch.append((window, *encode_window(window)))
            if len(batch) == BATCH_SIZE:
                break
        if not batch:
            raise RuntimeError(f"No real training windows found for {dataset}:{participant}")
        values = np.stack([r[1] for r in batch])
        # process_sensor receives NaNs so it constructs the attention mask; any
        # zero filling occurs only after validity has been represented explicitly.
        x = torch.from_numpy(values).float()
        from modeling_slip import process_sensor
        sensors = process_sensor(x, patch_size=PATCH_SIZE)
        with torch.no_grad():
            emb = model.get_sensor_embedding(sensors["input_ids"], sensors["attention_mask"], sensors["time_index"])
        if tuple(emb.shape) != (len(batch), 640) or not torch.isfinite(emb).all():
            raise RuntimeError(f"invalid teacher output for {dataset}: {tuple(emb.shape)}")
        report["datasets"][dataset] = {
            "participant_id": participant, "split": "train", "windows": len(batch),
            "input_shape": list(values.shape), "valid_sample_values": int(np.isfinite(values).sum()),
            "embedding_shape": list(emb.shape), "embedding_finite": True,
            "sleep_targets": sum(_targets(dataset, w)["sleep_mask"] for w, *_ in batch),
            "hr_targets": sum(_targets(dataset, w)["heart_rate_mask"] for w, *_ in batch),
        }
        if dataset == "ppg_dalia":
            gc.collect()
    return report


def _save_shard(path: Path, records: list, embeddings: np.ndarray, dataset: str,
                participant: str, split: str, first_idx: int) -> None:
    signals = np.stack([r["signal"] for r in records]).astype(np.float16)
    masks = np.packbits(np.stack([r["mask"] for r in records]).reshape(len(records), -1), axis=1)
    labels = [r["targets"] for r in records]
    metadata = {"dataset": dataset, "participant_id": participant, "split": split,
                "window_idx": [r["window_idx"] for r in records],
                "window_id": [r["window_id"] for r in records],
                "modality": [r["modality"] for r in records],
                "channel_order": CANONICAL_CHANNELS, "patch_size": PATCH_SIZE,
                "preprocessing_version": PREPROCESSING_VERSION, "grid_size": GRID_SIZE}
    with path.open("wb") as stream:
        np.savez_compressed(
            stream, signal=signals, valid_mask_packed=masks,
            teacher_embedding=embeddings.astype(np.float16),
            activity_task=np.asarray([r["activity_task"] for r in labels], dtype="U16"),
            activity=np.asarray([r["activity"] for r in labels], dtype=np.int16),
            sleep=np.asarray([r["sleep"] for r in labels], dtype=np.int16),
            sleep_mask=np.asarray([r["sleep_mask"] for r in labels], dtype=np.uint8),
            heart_rate=np.asarray([r["heart_rate"] for r in labels], dtype=np.float32),
            heart_rate_mask=np.asarray([r["heart_rate_mask"] for r in labels], dtype=np.uint8),
            metadata=np.asarray(json.dumps(metadata, separators=(",", ":"))),
        )


def extract_cache(batch_size: int = BATCH_SIZE, max_participants: int | None = None) -> dict:
    manifest = _manifest()
    schema = SensorSchema.load_from_yaml(SCHEMA_PATH)
    adapters = _dataset_adapters(schema, load_dataset_sources())
    model = _load_model()
    from modeling_slip import process_sensor
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    run_state_path = CACHE_ROOT / "extraction_run_state.json"
    if run_state_path.exists():
        run_state = json.loads(run_state_path.read_text(encoding="utf-8"))
    else:
        run_state = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        run_state_path.write_text(json.dumps(run_state, indent=2) + "\n", encoding="utf-8")
    report = {"status": "running", "patch_size": PATCH_SIZE,
              "preprocessing_version": PREPROCESSING_VERSION, "device": "cpu",
              "started_utc": run_state["started_utc"],
              "datasets": {}, "peak_working_set_bytes": 0}
    process = psutil.Process()
    for dataset in ("uci_har", "pamap2", "wesad", "ppg_dalia", "bidsleep"):
        report["datasets"][dataset] = {}
        split_map = manifest["datasets"][dataset]["splits"]
        participant_count = 0
        for split in ("train", "validation", "test"):
            for participant in split_map[split]:
                if max_participants is not None and participant_count >= max_participants:
                    break
                participant_count += 1
                pdir = CACHE_ROOT / dataset / split / participant
                pdir.mkdir(parents=True, exist_ok=True)
                marker = pdir / "complete.json"
                if marker.exists():
                    complete = json.loads(marker.read_text(encoding="utf-8"))
                    report["datasets"][dataset][participant] = {
                        "split": split, "windows": complete["windows"],
                        "shards": complete["shards"], "resumed_from_cache": True,
                    }
                    continue
                for stale in pdir.glob("shard_*.npz"):
                    stale.unlink()
                windows_seen = 0
                shard_idx = 0
                pending_x: list[np.ndarray] = []
                pending_records: list[dict] = []
                shard_records: list[dict] = []
                shard_embeddings: list[np.ndarray] = []
                source_stream = iter_participant(adapters[dataset], dataset, participant)

                def flush_inference_batch() -> None:
                    nonlocal shard_idx, pending_x, pending_records, shard_records, shard_embeddings
                    if not pending_records:
                        return
                    x = torch.from_numpy(np.stack(pending_x)).float()
                    sensors = process_sensor(x, patch_size=PATCH_SIZE)
                    with torch.no_grad():
                        result = model.get_sensor_embedding(sensors["input_ids"], sensors["attention_mask"], sensors["time_index"])
                    shard_records.extend(pending_records)
                    shard_embeddings.extend(result.detach().cpu().numpy())
                    pending_records, pending_x = [], []
                    if len(shard_records) >= 128:
                        _save_shard(pdir / f"shard_{shard_idx:05d}.npz", shard_records,
                                    np.stack(shard_embeddings), dataset, participant, split,
                                    shard_records[0]["window_idx"])
                        shard_idx += 1
                        shard_records, shard_embeddings = [], []

                for window in source_stream:
                    signal, mask = encode_window(window)
                    pending_x.append(signal)
                    targets = _targets(dataset, window)
                    pending_records.append({"signal": np.nan_to_num(signal, nan=0.0), "mask": mask,
                                            "targets": targets, "window_idx": windows_seen,
                                            "window_id": window.window_id,
                                            "modality": sorted(window.modalities.keys())})
                    windows_seen += 1
                    if len(pending_records) >= batch_size:
                        flush_inference_batch()
                    if windows_seen % max(batch_size * 16, 128) == 0:
                        report["peak_working_set_bytes"] = max(report["peak_working_set_bytes"],
                            getattr(process.memory_info(), "peak_wset", process.memory_info().rss))
                flush_inference_batch()
                if shard_records:
                    _save_shard(pdir / f"shard_{shard_idx:05d}.npz", shard_records,
                                np.stack(shard_embeddings), dataset, participant, split,
                                shard_records[0]["window_idx"])
                    shard_idx += 1
                if not windows_seen:
                    raise RuntimeError(f"No windows extracted from {dataset}:{participant} ({split})")
                marker.write_text(json.dumps({"dataset": dataset, "participant_id": participant,
                    "split": split, "windows": windows_seen, "shards": shard_idx,
                    "patch_size": PATCH_SIZE, "preprocessing_version": PREPROCESSING_VERSION}, indent=2),
                    encoding="utf-8")
                report["datasets"][dataset][participant] = {"split": split,
                    "windows": windows_seen, "shards": shard_idx}
                gc.collect()
            if max_participants is not None and participant_count >= max_participants:
                break
        if max_participants is not None and participant_count >= max_participants:
            break
    report["status"] = "complete" if max_participants is None else "partial"
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_state["finished_utc"] = report["finished_utc"]
    run_state_path.write_text(json.dumps(run_state, indent=2) + "\n", encoding="utf-8")
    out = PHASE_A / "artifacts" / "slip_teacher_cache_report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-participants", type=int)
    args = parser.parse_args()
    report = verify_real_batches() if args.verify_only else extract_cache(args.batch_size, args.max_participants)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
