"""
Unit and Integration Tests for Phase A Dataset Adapters & Preprocessing.
Tests UCI HAR, PAMAP2, WESAD adapters, subject-independent splitting,
window alignment, and schema conformance.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

# Ensure phase-a root is in python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import MultimodalWindow
from preprocessing.base_adapter import BaseDatasetAdapter
from preprocessing.uci_har_adapter import UciHarAdapter
from preprocessing.pamap2_adapter import Pamap2Adapter
from preprocessing.wesad_adapter import WesadAdapter
from preprocessing.windowing import slice_into_modality_windows
from preprocessing.alignment import align_multi_rate_streams


class TestDatasetAdapters(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.schema_path = Path(__file__).parent.parent / "config" / "sensor_schema.yaml"
        cls.schema = SensorSchema.load_from_yaml(cls.schema_path)
        cls.raw_base = Path(__file__).parent.parent / "datasets" / "raw"

    def test_uci_har_adapter(self):
        """Verify UCI HAR adapter participant listing, subject splitting, and window generation."""
        uci_dir = self.raw_base / "uci_har"
        adapter = UciHarAdapter(uci_dir, self.schema)

        # 1. Check all 30 participants present
        participants = adapter.list_participants()
        self.assertEqual(len(participants), 30)
        self.assertIn("sub_01", participants)
        self.assertIn("sub_30", participants)

        # 2. Check Rule A: Subject-independent train/test split
        train_subs, test_subs = adapter.train_test_split_by_subject(test_ratio=0.2, seed=42)
        self.assertEqual(len(train_subs) + len(test_subs), 30)
        # Disjoint sets check
        intersection = set(train_subs).intersection(set(test_subs))
        self.assertEqual(len(intersection), 0, "Train and test participants must be completely disjoint!")

        # 3. Load participant windows (sub_01)
        windows = adapter.load_participant_windows("sub_01", window_sec=2.0, overlap_sec=1.0)
        self.assertGreater(len(windows), 0)

        # Check first window structure
        w0 = windows[0]
        self.assertIsInstance(w0, MultimodalWindow)
        self.assertTrue(w0.has_modality("accelerometer"))
        self.assertTrue(w0.has_modality("gyroscope"))
        # UCI HAR should NOT fabricate PPG or EDA (Rule D)
        self.assertFalse(w0.has_modality("ppg"))
        self.assertFalse(w0.has_modality("eda"))

        acc = w0.get_modality("accelerometer")
        self.assertEqual(acc.num_samples, 100) # 2.0s @ 50 Hz
        self.assertEqual(acc.num_channels, 3)
        self.assertAlmostEqual(acc.duration_seconds, 1.98, places=2)

        # Check validation against locked schema
        issues = w0.validate(self.schema)
        self.assertEqual(len(issues), 0, f"Schema validation failed: {issues}")

    def test_pamap2_adapter(self):
        """Verify PAMAP2 adapter participant listing, subject splitting, and window generation."""
        pamap_dir = self.raw_base / "pamap2"
        adapter = Pamap2Adapter(pamap_dir, self.schema)

        # 1. Check all 9 participants present
        participants = adapter.list_participants()
        self.assertEqual(len(participants), 9)
        self.assertIn("subject101", participants)

        # 2. Subject-independent split
        train_subs, test_subs = adapter.train_test_split_by_subject(test_ratio=0.22, seed=42)
        self.assertEqual(len(train_subs) + len(test_subs), 9)
        self.assertEqual(len(set(train_subs).intersection(set(test_subs))), 0)

        # 3. Load subject101 windows
        windows = adapter.load_participant_windows("subject101", window_sec=2.0, overlap_sec=1.0)
        self.assertGreater(len(windows), 0)

        w0 = windows[0]
        self.assertTrue(w0.has_modality("accelerometer"))
        self.assertTrue(w0.has_modality("gyroscope"))

        acc = w0.get_modality("accelerometer")
        self.assertGreater(acc.num_samples, 50)
        self.assertEqual(acc.num_channels, 3)

    def test_windowing_and_alignment_engines(self):
        """Verify multi-rate alignment without resampling."""
        # Stream 1: 50 Hz IMU (200 samples = 4 seconds)
        ts_50hz = np.arange(0, 200 * 20000, 20000, dtype=np.int64)
        data_50hz = np.ones((200, 3), dtype=np.float32)
        mask_50hz = np.full((200, 3), DataQuality.VALID, dtype=np.uint8)

        # Stream 2: 4 Hz EDA (16 samples = 4 seconds)
        ts_4hz = np.arange(0, 16 * 250000, 250000, dtype=np.int64)
        data_4hz = np.full((16, 1), 3.2, dtype=np.float32)
        mask_4hz = np.full((16, 1), DataQuality.VALID, dtype=np.uint8)

        streams = {
            "accelerometer": {
                "channel_names": ["accel_x", "accel_y", "accel_z"],
                "timestamps_us": ts_50hz,
                "data": data_50hz,
                "quality_mask": mask_50hz,
            },
            "eda": {
                "channel_names": ["eda"],
                "timestamps_us": ts_4hz,
                "data": data_4hz,
                "quality_mask": mask_4hz,
            },
        }

        aligned_windows = align_multi_rate_streams(
            streams,
            window_sec=2.0,
            overlap_sec=1.0,
            dataset_name="synthetic",
            participant_id="sub_test",
        )

        self.assertGreater(len(aligned_windows), 0)
        w0 = aligned_windows[0]
        self.assertAlmostEqual(w0.duration_seconds, 2.0, places=2)
        self.assertEqual(w0.get_modality("accelerometer").num_samples, 100)
        self.assertEqual(w0.get_modality("eda").num_samples, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
