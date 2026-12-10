from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PHASE_A = ROOT / "phase-a"
sys.path.insert(0, str(PHASE_A / "student"))
sys.path.insert(0, str(PHASE_A))

from student.distillation_losses import masked_multitask_loss, representation_distillation_loss
from student.multitask_model import MultitaskWearableStudent
from student.stream_teacher_cache import encode_window
from src.sensor_record import ModalityWindow, MultimodalWindow
from src.sensor_schema import DataQuality


def test_masked_multitask_model_and_representation_losses():
    model = MultitaskWearableStudent({"uci_har": 6, "pamap2": 18})
    signal = torch.randn(4, 10, 256)
    valid = torch.ones_like(signal)
    valid[1, 6:] = 0
    output = model(signal, valid)
    assert output["activity"]["uci_har"].shape == (4, 6)
    assert output["activity"]["pamap2"].shape == (4, 18)
    assert output["sleep"].shape == (4, 5)
    assert output["heart_rate"].shape == (4,)
    assert output["projection"].shape == (4, 640)
    targets = {
        "activity_uci_har": torch.tensor([0, 1, 2, 3]),
        "activity_uci_har_mask": torch.tensor([1, 0, 0, 0]),
        "activity_pamap2": torch.tensor([0, 1, 2, 3]),
        "activity_pamap2_mask": torch.zeros(4),
        "sleep": torch.tensor([0, 1, 2, 3]), "sleep_mask": torch.zeros(4),
        "heart_rate": torch.zeros(4), "heart_rate_mask": torch.zeros(4),
    }
    supervised, _ = masked_multitask_loss(output, targets)
    kd, _ = representation_distillation_loss(output["projection"], torch.randn(4, 640))
    assert torch.isfinite(supervised) and supervised.item() > 0
    assert torch.isfinite(kd) and kd.item() >= 0


def test_irregular_bidsleep_hr_alignment_preserves_missing_mask():
    start, end = 0, 30_000_000
    window = MultimodalWindow("bidsleep_test", start, end, "N2", {
        "dataset": "bidsleep", "sleep_stage_code": 2, "sleep_stage_mask": True,
        "auxiliary_streams": {"heart_rate": {
            "timestamps_us": np.asarray([2, 10, 20, 28], dtype=np.int64) * 1_000_000,
            "data": np.asarray([[60.], [np.nan], [68.], [72.]], dtype=np.float32),
            "quality_mask": np.asarray([[DataQuality.VALID], [DataQuality.DROPPED],
                                         [DataQuality.VALID], [DataQuality.VALID]], dtype=np.uint8),
            "channel_names": ["heart_rate_bpm"],
        }},
    })
    times = np.asarray([1, 2, 3, 4], dtype=np.int64) * 1_000_000
    accel = ModalityWindow("accelerometer", ["accel_x", "accel_y", "accel_z"], times,
        np.ones((4, 3), dtype=np.float32), np.full((4, 3), DataQuality.VALID, dtype=np.uint8))
    window.add_modality(accel)
    signal, valid = encode_window(window)
    assert signal.shape == (10, 256) and valid.shape == (10, 256)
    assert valid[:3].any()
    assert valid[9].any() and not valid[9].all()
    assert not valid[3:9].any()
    assert np.isfinite(signal[valid]).all()
    assert np.isnan(signal[~valid]).all()


def test_split_manifest_is_participant_disjoint():
    manifest = json.loads((PHASE_A / "artifacts" / "participant_split_manifests.json").read_text())
    for dataset, entry in manifest["datasets"].items():
        parts = [p for split in entry["splits"].values() for p in split]
        assert len(parts) == len(set(parts)), dataset
