"""Verify a native Windows CUDA PyTorch environment with a small train step."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

RUN = Path(__file__).resolve().parent
report = {
    "python_version": sys.version,
    "torch_version": torch.__version__,
    "torch_cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device": None,
    "matrix_multiplication": "not_run",
    "forward_backward": "not_run",
    "peak_memory_allocated_bytes": None,
    "peak_memory_reserved_bytes": None,
    "nvidia_smi": None,
}
if not torch.cuda.is_available():
    report["status"] = "failed"
    report["failure"] = "torch.cuda.is_available() returned False"
else:
    device = torch.device("cuda:0")
    report["device"] = torch.cuda.get_device_name(0)
    report["device_capability"] = list(torch.cuda.get_device_capability(0))
    torch.cuda.reset_peak_memory_stats(device)
    a = torch.randn((512, 512), device=device)
    b = torch.randn((512, 512), device=device)
    c = a @ b
    torch.cuda.synchronize()
    report["matrix_multiplication"] = {"shape": list(c.shape), "finite": bool(torch.isfinite(c).all().item())}
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn((128, 64), device=device)
    target = torch.randint(0, 6, (128,), device=device)
    started = time.perf_counter()
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, target)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    report["forward_backward"] = {
        "input_shape": list(x.shape), "output_shape": list(logits.shape),
        "finite_loss": bool(torch.isfinite(loss).item()), "loss": float(loss.item()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    report["peak_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    report["peak_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    report["device_total_memory_bytes"] = int(torch.cuda.get_device_properties(device).total_memory)
    try:
        report["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,memory.used", "--format=csv"],
            text=True, stderr=subprocess.STDOUT, timeout=20,
        ).strip()
    except Exception as exc:
        report["nvidia_smi_error"] = repr(exc)
    expected_name = "GTX 1650"
    ok = expected_name in report["device"] and report["matrix_multiplication"]["finite"] and report["forward_backward"]["finite_loss"]
    report["status"] = "passed" if ok else "failed"
(RUN / "gpu_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
if report["status"] != "passed":
    raise SystemExit(1)
