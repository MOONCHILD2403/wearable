"""One-window local smoke test for the official frozen SLIP teacher.

This Phase 1 utility intentionally reads one UCI HAR training participant and
does not create a dataset cache or enumerate the full dataset.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import sys
import struct
import time
import traceback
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

from preprocessing.uci_har_adapter import UciHarAdapter  # noqa: E402
from src.sensor_schema import DataQuality, SensorSchema  # noqa: E402


MODEL_DIR = PROJECT_ROOT / "checkpoints" / "slip_official"
MANIFEST = PHASE_A / "artifacts" / "participant_split_manifests.json"
SCHEMA = PHASE_A / "config" / "sensor_schema.yaml"
UCI_ROOT = PHASE_A / "datasets" / "raw" / "uci_har"
REPORT_PATH = PHASE_A / "artifacts" / "slip_teacher_smoke.json"
PATCH_SIZE = 32


def _window_tensor(participant_id: str) -> tuple[torch.Tensor, dict]:
    schema = SensorSchema.load_from_yaml(SCHEMA)
    adapter = UciHarAdapter(UCI_ROOT, schema)
    windows = adapter.load_participant_windows(
        participant_id, window_sec=2.0, overlap_sec=1.0
    )
    if not windows:
        raise RuntimeError(f"No UCI HAR window found for train participant {participant_id}")
    window = windows[0]
    streams = [window.get_modality(name) for name in ("accelerometer", "gyroscope")]
    if any(stream is None for stream in streams):
        raise RuntimeError("Selected UCI HAR window is missing accelerometer or gyroscope")
    values = np.concatenate([stream.data for stream in streams], axis=1)
    valid = np.concatenate(
        [stream.quality_mask == DataQuality.VALID for stream in streams], axis=1
    )
    # SLIP's official processor converts NaNs into masked/padded values. Preserve
    # validity through that input mask rather than treating invalid readings as data.
    values = np.where(valid, values, np.nan).astype(np.float32, copy=False)
    if values.shape != (100, 6):
        raise RuntimeError(f"Unexpected UCI HAR signal shape {values.shape}; expected (100,6)")
    return torch.from_numpy(values.T[None, ...]), {
        "dataset": "uci_har",
        "participant_id": participant_id,
        "window_id": window.window_id,
        "label": window.label,
        "input_shape_before_patchify": [1, 6, 100],
        "valid_sample_values": int(valid.sum()),
        "total_sample_values": int(valid.size),
        "channel_order": [
            "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"
        ],
        "source_sample_rate_hz": 50.0,
    }


def _write_report(report: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _checkpoint_inventory() -> dict:
    path = MODEL_DIR / "model.safetensors"
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    tensor_headers = {key: value for key, value in header.items() if key != "__metadata__"}
    stored_by_component: dict[str, int] = {}
    stored_numel = 0
    for key, value in tensor_headers.items():
        count = math.prod(value["shape"])
        stored_numel += count
        component = key.split(".", 1)[0]
        stored_by_component[component] = stored_by_component.get(component, 0) + count

    # Gemma ties its vocabulary embedding and output head. Safetensors stores
    # both keys, so verify their bytes before subtracting the duplicate.
    head_key = "multimodalModel.model.lm_head.weight"
    embed_key = "multimodalModel.model.model.embed_tokens.weight"
    head_info, embed_info = tensor_headers[head_key], tensor_headers[embed_key]
    data_start = 8 + header_size

    def digest_tensor(offsets: list[int]) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            stream.seek(data_start + offsets[0])
            remaining = offsets[1] - offsets[0]
            while remaining:
                block = stream.read(min(remaining, 4 * 1024 * 1024))
                if not block:
                    raise IOError("Unexpected EOF while verifying tied checkpoint tensors")
                digest.update(block)
                remaining -= len(block)
        return digest.hexdigest()

    head_hash = digest_tensor(head_info["data_offsets"])
    embed_hash = digest_tensor(embed_info["data_offsets"])
    tied_equal = head_info["shape"] == embed_info["shape"] and head_hash == embed_hash
    duplicate_numel = math.prod(head_info["shape"]) if tied_equal else 0
    unique_by_component = dict(stored_by_component)
    if duplicate_numel:
        unique_by_component["multimodalModel"] -= duplicate_numel
    return {
        "tensor_key_count": len(tensor_headers),
        "stored_state_dict_numel": stored_numel,
        "stored_dtype_counts_numel": {
            dtype: sum(math.prod(value["shape"]) for value in tensor_headers.values()
                       if value["dtype"] == dtype)
            for dtype in sorted({value["dtype"] for value in tensor_headers.values()})
        },
        "stored_parameter_numel_by_component": stored_by_component,
        "tied_embedding_output_head": {
            "embedding_key": embed_key,
            "output_head_key": head_key,
            "shape": head_info["shape"],
            "byte_identical": tied_equal,
            "duplicate_numel_removed": duplicate_numel,
            "sha256": head_hash if tied_equal else None,
        },
        "unique_parameter_numel": stored_numel - duplicate_numel,
        "unique_parameter_numel_by_component": unique_by_component,
        "unique_fp32_weight_bytes": (stored_numel - duplicate_numel) * 4,
        "unique_fp16_weight_bytes": (stored_numel - duplicate_numel) * 2,
    }


class FrozenSlipSensorPath(torch.nn.Module):
    """Official SLIP sensor encoder/pooler/projection without constructing Gemma."""

    def __init__(self, architecture, config: dict):
        super().__init__()
        self.official_model_class = architecture.SLIPModel
        sensor_cfg = dict(config["sensor_encoder"])
        common_dim = int(config["common_dim"])
        sensor_dim = int(sensor_cfg["embed_dim"])
        self.sensor_encoder = architecture.SensorTransformerModel(**sensor_cfg)
        self.img_queries = torch.nn.Parameter(
            torch.empty(int(config["num_img_queries"]) + 1, common_dim)
        )
        self.img_attn_pool = architecture.AttentionPooling(
            dim=common_dim,
            context_dim=sensor_dim,
            num_heads=int(config["num_heads"]),
        )
        self.img_to_latents = architecture.EmbedToLatents(common_dim, common_dim)

    def embed_sensor(self, sensors, sensor_attn_mask=None, time_index=None):
        # Call the method from the official SLIP class.
        return self.official_model_class.embed_sensor(self, sensors, sensor_attn_mask, time_index)

    def get_sensor_embedding(self, input_ids, mask, time_index):
        # This method invokes only embed_sensor and img_to_latents, not Gemma.
        return self.official_model_class.get_sensor_embedding(self, input_ids, mask, time_index)


def run() -> dict:
    process = psutil.Process()
    memory_before = process.memory_info().rss
    system_available_before = psutil.virtual_memory().available
    report: dict = {
        "schema_version": 1,
        "status": "running",
        "model_id": "leochen085/SLIP",
        "model_revision": "327fd7e9f34f6dbcdb79481b5a680fabf92d3795",
        "model_path": str(MODEL_DIR),
        "checkpoint_size_bytes": (MODEL_DIR / "model.safetensors").stat().st_size,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ram_before_load_bytes": memory_before,
        "system_available_ram_before_bytes": system_available_before,
        "missing_keys": [],
        "unexpected_keys": [],
    }
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        train_ids = manifest["datasets"]["uci_har"]["splits"]["train"]
        if not train_ids:
            raise RuntimeError("UCI HAR training participant split is empty")
        participant_id = sorted(train_ids)[0]
        x, input_meta = _window_tensor(participant_id)
        report["input"] = input_meta
        report["patch_size"] = PATCH_SIZE
        report["device_fallback_reason"] = (
            "CUDA is unavailable: installed torch is CPU-only (torch.cuda.is_available()=False)."
            if not torch.cuda.is_available()
            else None
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        report["device"] = str(device)
        report["inference_dtype"] = str(dtype)

        load_start = time.perf_counter()
        sys.path.insert(0, str(MODEL_DIR))
        import modeling_slip as slip_architecture

        config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        report["full_model_load_blocker"] = (
            "Official SLIPModel construction requests google/gemma-3-270m config; Hugging Face "
            "returned 401 because this environment has no Gemma access. The official sensor-only "
            "components are isolated below and use SLIPModel.get_sensor_embedding directly."
        )
        model = FrozenSlipSensorPath(slip_architecture, config)
        expected_component_keys = set(model.state_dict())
        used_prefixes = ("sensor_encoder.", "img_attn_pool.", "img_to_latents.")
        checkpoint_path = MODEL_DIR / "model.safetensors"
        report["checkpoint_inventory"] = _checkpoint_inventory()
        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
            all_checkpoint_keys = set(checkpoint.keys())
            selected_keys = {
                key for key in all_checkpoint_keys
                if key == "img_queries" or key.startswith(used_prefixes)
            }
            report["missing_keys"] = sorted(expected_component_keys - selected_keys)
            report["unexpected_keys"] = sorted(selected_keys - expected_component_keys)
            report["unused_checkpoint_keys"] = sorted(all_checkpoint_keys - selected_keys)
            report["checkpoint_tensor_key_count"] = len(all_checkpoint_keys)
            report["sensor_component_key_count"] = len(selected_keys)
            if report["missing_keys"] or report["unexpected_keys"]:
                raise RuntimeError(
                    "Official sensor component state_dict mismatch; refusing inference with "
                    "random or partially loaded sensor parameters."
                )
            selected_state = {
                key: checkpoint.get_tensor(key) for key in sorted(selected_keys)
            }
        load_result = model.load_state_dict(selected_state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            report["missing_keys"] = list(load_result.missing_keys)
            report["unexpected_keys"] = list(load_result.unexpected_keys)
            raise RuntimeError("Strict sensor component load reported missing/unexpected weights")
        del selected_state
        report["strict_component_load"] = True
        report["load_seconds"] = round(time.perf_counter() - load_start, 4)
        model.eval()
        dropout_overrides = 0
        for module in model.modules():
            # The official attention code passes these values directly to
            # scaled_dot_product_attention; PyTorch applies functional dropout
            # even in eval() unless dropout_p is explicitly zero.
            if hasattr(module, "attention_dropout"):
                module.attention_dropout = 0.0
                dropout_overrides += 1
            if hasattr(module, "attn_dropout"):
                module.attn_dropout = 0.0
                dropout_overrides += 1
        report["eval_attention_dropout_overrides"] = dropout_overrides
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(device=device, dtype=dtype)
        report["unique_model_parameter_count"] = sum(p.numel() for p in model.parameters())
        report["model_config"] = {
            "sensor_embed_dim": int(config["sensor_encoder"]["embed_dim"]),
            "sensor_depth": int(config["sensor_encoder"]["depth"]),
            "sensor_heads": int(config["sensor_encoder"]["num_heads"]),
            "common_embedding_dim": int(config["common_dim"]),
            "patch_embedding_base_size": 32,
            "requested_runtime_patch_size": PATCH_SIZE,
        }

        sensors = slip_architecture.process_sensor(x, patch_size=PATCH_SIZE)
        report["patch_tensor_shape_per_channel"] = list(
            sensors["input_ids"][0][0].shape
        )
        with torch.no_grad():
            warm = model.get_sensor_embedding(
                sensors["input_ids"], sensors["attention_mask"], sensors["time_index"]
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            first = model.get_sensor_embedding(
                sensors["input_ids"], sensors["attention_mask"], sensors["time_index"]
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency = time.perf_counter() - started
            second = model.get_sensor_embedding(
                sensors["input_ids"], sensors["attention_mask"], sensors["time_index"]
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        deterministic = torch.allclose(first, second, atol=1e-6, rtol=0.0)
        finite = bool(torch.isfinite(first).all().item())
        expected_shape = (1, int(config["common_dim"]))
        shape_ok = tuple(first.shape) == expected_shape
        report.update({
            "warmup_output_shape": list(warm.shape),
            "output_shape": list(first.shape),
            "output_dtype": str(first.dtype),
            "output_finite": finite,
            "deterministic_atol_1e-6_rtol_0": deterministic,
            "latency_seconds_single_window": round(latency, 6),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "peak_ram_bytes": getattr(process.memory_info(), "peak_wset", process.memory_info().rss),
            "peak_ram_delta_from_start_bytes": max(
                0,
                getattr(process.memory_info(), "peak_wset", process.memory_info().rss) - memory_before,
            ),
            "system_available_ram_after_bytes": psutil.virtual_memory().available,
            "system_available_ram_delta_bytes": (
                psutil.virtual_memory().available - system_available_before
            ),
            "expected_output_shape": list(expected_shape),
            "shape_ok": shape_ok,
            "status": "passed" if deterministic and finite and shape_ok else "failed",
        })
        if report["status"] != "passed":
            raise RuntimeError("SLIP embedding smoke assertions failed")
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        try:
            report["peak_ram_bytes"] = getattr(
                process.memory_info(), "peak_wset", process.memory_info().rss
            )
            report["peak_ram_delta_from_start_bytes"] = max(
                0, report["peak_ram_bytes"] - memory_before
            )
        except Exception:
            pass
        raise
    finally:
        _write_report(report)


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: v for k, v in result.items() if k != "traceback"}, indent=2))
