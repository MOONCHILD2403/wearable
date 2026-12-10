"""Load the official GitHub NormWear release and verify its encoder interface."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parent
CHECKPOINT = RUN / "checkpoints" / "normwear_pretrain_ckpt.pth"
sys.path.insert(0, str(RUN))
from NormWear_source.main_model import NormWearModel  # noqa: E402

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable in the selected project environment")
device = torch.device("cuda:0")
torch.cuda.current_device()
torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(0)
started = time.perf_counter()
model = NormWearModel(optimized_cwt=True).to(device).eval()
state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.backbone.load_state_dict(state, strict=True)
load_seconds = time.perf_counter() - started
x = torch.linspace(-1.0, 1.0, 128, dtype=torch.float32).repeat(1, 3, 1)
torch.cuda.synchronize()
started = time.perf_counter()
with torch.inference_mode():
    out = model.get_embedding(x, sampling_rate=64, device=device)
torch.cuda.synchronize()
inference_seconds = time.perf_counter() - started
if out.ndim != 4 or out.shape[0] != 1 or out.shape[1] != 3 or out.shape[-1] != 768:
    raise RuntimeError(f"Unexpected NormWear output shape: {tuple(out.shape)}")
if not torch.isfinite(out).all():
    raise RuntimeError("NormWear output contains non-finite values")
report = {
    "status": "passed",
    "checkpoint_loaded_strictly": True,
    "checkpoint_tensor_count": len(state),
    "source_tag": "v1.0.0-alpha",
    "source_commit": "ae87d940d907e1a0d104d313bde968aa8ce23099",
    "checkpoint_path": str(CHECKPOINT),
    "checkpoint_size_bytes": CHECKPOINT.stat().st_size,
    "checkpoint_sha256": sha256(CHECKPOINT),
    "torch_version": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "device_capability": list(torch.cuda.get_device_capability(0)),
    "dummy_input_shape": list(x.shape),
    "sampling_rate_hz": 64,
    "output_shape": list(out.shape),
    "finite_output": True,
    "model_load_seconds": load_seconds,
    "single_window_inference_seconds": inference_seconds,
    "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
    "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
}
(RUN / "normwear_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
