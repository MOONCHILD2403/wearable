"""Integrity and adapter smoke tests for the optional hard-link BIDSleep subset."""
from __future__ import annotations

import csv
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

PHASE_A = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE_A))
from preprocessing.bidsleep_adapter import BIDSleepAdapter  # noqa: E402
from src.sensor_schema import SensorSchema  # noqa: E402


@unittest.skipUnless(os.environ.get("BIDSLEEP_SUBSET_ROOT"), "set BIDSLEEP_SUBSET_ROOT to validate the local linked subset")
class TestReducedBidsleepSubset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["BIDSLEEP_SUBSET_ROOT"])
        cls.source = Path(os.environ.get(
            "BIDSLEEP_SOURCE_ROOT",
            r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1",
        ))
        cls.run_dir = PHASE_A / "experiments" / "bidsleep_reduction_20261210"
        cls.manifest = json.loads((cls.root / "SUBSET_MANIFEST.json").read_text(encoding="utf-8"))
        cls.validation = json.loads((cls.run_dir / "subset_linked_adapter_validation.json").read_text(encoding="utf-8"))
        cls.adapter = BIDSleepAdapter(cls.root, SensorSchema.load_from_yaml(PHASE_A / "config" / "sensor_schema.yaml"))

    def test_exact_ten_participants_and_existing_split_isolation(self):
        groups = self.manifest["participants_by_existing_split"]
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"train": 6, "validation": 2, "test": 2})
        sets = [set(groups[k]) for k in ("train", "validation", "test")]
        self.assertEqual(len(set.union(*sets)), 10)
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(set(self.adapter.list_participants()), set.union(*sets))
        self.assertEqual(self.validation["status"], "passed")
        self.assertEqual(len(self.validation["participants"]), 10)
        for split, counts in self.validation["all_supported_stages_per_split"].items():
            self.assertTrue(all(counts[s] > 0 for s in ("WAKE", "N1", "N2", "N3", "REM")), split)

    def test_retained_files_are_byte_identical_ntfs_hardlinks(self):
        with (self.run_dir / "retained_manifest.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 238)
        for row in rows:
            source = self.source / row["source_relative_path"]
            linked = self.root / row["subset_relative_path"]
            self.assertEqual(source.stat().st_dev, linked.stat().st_dev)
            self.assertEqual(source.stat().st_ino, linked.stat().st_ino)
            self.assertGreaterEqual(linked.stat().st_nlink, 2)
            self.assertEqual(source.stat().st_size, linked.stat().st_size)

    def test_adapter_reads_one_epoch_for_each_participant(self):
        for pid in sorted(self.adapter.list_participants()):
            nights = self.adapter.list_nights(pid)
            self.assertTrue(nights, pid)
            iterator = self.adapter.iter_night_windows(pid, nights[0])
            window = next(iterator)
            iterator.close()
            self.assertEqual(window.metadata["participant_id"], pid)
            self.assertEqual(window.end_time_us - window.start_time_us, 30_000_000)
            self.assertIn(window.label, ("WAKE", "N1", "N2", "N3", "REM", "UNKNOWN"))
            if window.has_modality("accelerometer"):
                signal = window.get_modality("accelerometer")
                self.assertEqual(signal.channel_names, ["accel_x", "accel_y", "accel_z"])
                self.assertEqual(signal.data.shape, signal.quality_mask.shape)
                self.assertEqual(signal.data.shape[0], len(signal.timestamps_us))
                self.assertTrue(np.all(np.diff(signal.timestamps_us) > 0))
            hr = window.metadata["auxiliary_streams"]["heart_rate"]
            self.assertEqual(hr["data"].shape, hr["quality_mask"].shape)
            self.assertEqual(hr["data"].shape[0], len(hr["timestamps_us"]))


if __name__ == "__main__":
    unittest.main()
