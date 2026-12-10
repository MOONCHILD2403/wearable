"""Integration checks for the observed BIDSleep/PPG-DaLiA and WESAD sources."""

from __future__ import annotations

import csv
import gc
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.io import loadmat, savemat

PHASE_A_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE_A_ROOT))

from preprocessing.bidsleep_adapter import BIDSLEEP_LABELS, BIDSleepAdapter  # noqa: E402
from preprocessing.dataset_sources import load_dataset_sources  # noqa: E402
from preprocessing.ecg_hr import detect_rpeaks_chunked, match_peaks  # noqa: E402
from preprocessing.ppg_dalia_adapter import PpgDaliaAdapter  # noqa: E402
from preprocessing.wesad_adapter import WesadAdapter  # noqa: E402
from src.sensor_schema import DataQuality, SensorSchema  # noqa: E402


class TestDatasetIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = load_dataset_sources()
        cls.schema = SensorSchema.load_from_yaml(PHASE_A_ROOT / "config" / "sensor_schema.yaml")
        cls.manifest = json.loads(
            (PHASE_A_ROOT / "artifacts" / "participant_split_manifests.json").read_text(encoding="utf-8")
        )

    def test_all_participant_manifests_are_disjoint_and_complete(self):
        expected_counts = {
            "uci_har": (19, 5, 6),
            "pamap2": (6, 1, 2),
            "wesad": (10, 2, 3),
            "bidsleep": (30, 8, 9),
            "ppg_dalia": (10, 2, 3),
        }
        for dataset, (n_train, n_val, n_test) in expected_counts.items():
            entry = self.manifest["datasets"][dataset]
            splits = entry["splits"]
            groups = [set(splits[name]) for name in ("train", "validation", "test")]
            self.assertEqual([len(g) for g in groups], [n_train, n_val, n_test])
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])
            self.assertEqual(set.union(*groups), set(entry["participants"]))

    def test_bidsleep_actual_night_alignment_and_shapes(self):
        root = Path(self.sources["bidsleep"]["root"])
        adapter = BIDSleepAdapter(
            root, self.schema,
            label_source="expert_label", timezone="America/New_York",
        )
        participants = adapter.list_participants()
        self.assertGreater(len(participants), 0)
        subset_manifest_path = PHASE_A_ROOT / "experiments" / "bidsleep_reduction_20261210" / "subset_final_validation.json"
        subset_manifest = json.loads(subset_manifest_path.read_text(encoding="utf-8"))
        expected = set(subset_manifest["participants"])
        self.assertEqual(set(participants), expected)
        participant_id = next(
            p for p in sorted(expected)
            if any((root / p / night / "labels.mat").is_file() for night in adapter.list_nights(p))
        )
        night_id = adapter.list_nights(participant_id)[0]
        night_dir = root / participant_id / night_id
        labels = loadmat(night_dir / "labels.mat", squeeze_me=True, struct_as_record=False)
        rec_start = labels["recStart"]
        if isinstance(rec_start, np.ndarray):
            rec_start = rec_start.item()
        expected_start = datetime.strptime(str(rec_start), "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=ZoneInfo("America/New_York")
        )
        iterator = adapter.iter_night_windows(participant_id, night_id)
        window = next(w for w in iterator if w.metadata.get("sleep_stage_mask"))
        iterator.close()
        self.assertIn(window.label, BIDSLEEP_LABELS.values())
        self.assertTrue(window.metadata["sleep_stage_mask"])
        delta_us = window.start_time_us - int(expected_start.timestamp() * 1_000_000)
        self.assertGreaterEqual(delta_us, 0)
        self.assertEqual(delta_us % 30_000_000, 0)
        self.assertTrue(window.has_modality("accelerometer"))
        accelerometer = window.get_modality("accelerometer")
        self.assertEqual(accelerometer.data.shape[1], 3)
        self.assertEqual(accelerometer.channel_names, ["accel_x", "accel_y", "accel_z"])
        self.assertGreater(accelerometer.num_samples, 1000)
        self.assertLess(accelerometer.num_samples, 1800)
        self.assertTrue(np.all(np.diff(accelerometer.timestamps_us) > 0))
        auxiliary_hr = window.metadata["auxiliary_streams"]["heart_rate"]
        self.assertEqual(auxiliary_hr["channel_names"], ["heart_rate_bpm"])
        self.assertGreater(auxiliary_hr["data"].shape[0], 0)
        self.assertAlmostEqual(window.duration_seconds, 30.0)

    def test_bidsleep_missing_values_unknown_labels_and_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            night = root / "BidslabTest" / "1"
            night.mkdir(parents=True)
            rec_start = "2021-12-02 23:11:25"
            epoch = datetime.strptime(rec_start, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=ZoneInfo("America/New_York")
            ).timestamp()
            savemat(night / "labels.mat", {
                "recStart": rec_start,
                "expert_label": np.array([0, 5], dtype=np.uint8),
                "dreem_label": np.array([0, 4], dtype=np.uint8),
            })
            with (night / "motion.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Timestamp", "x", "y", "z"])
                writer.writerow([epoch + 1, 0.1, "nan", 0.3])
                writer.writerow([epoch + 31, 0.2, 0.3, 0.4])
            with (night / "hr.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow([epoch + 2, 70])
                writer.writerow([epoch + 32, ""])

            adapter = BIDSleepAdapter(root, self.schema)
            windows = list(adapter.iter_night_windows("BidslabTest", "1"))
            self.assertEqual([w.label for w in windows], ["WAKE", "UNKNOWN"])
            self.assertEqual(windows[0].metadata["sleep_stage_mask"], True)
            self.assertEqual(windows[1].metadata["sleep_stage_mask"], False)
            accel = windows[0].get_modality("accelerometer")
            self.assertTrue(np.isnan(accel.data[0, 1]))
            self.assertEqual(int(accel.quality_mask[0, 1]), int(DataQuality.DROPPED))
            hr = windows[1].metadata["auxiliary_streams"]["heart_rate"]
            self.assertTrue(np.isnan(hr["data"][0, 0]))
            self.assertEqual(int(hr["quality_mask"][0, 0]), int(DataQuality.DROPPED))

            no_label = root / "BidslabTest" / "2"
            no_label.mkdir()
            before = adapter.audit_counts["nights_without_label_file"]
            self.assertEqual(list(adapter.iter_night_windows("BidslabTest", "2")), [])
            self.assertEqual(adapter.audit_counts["nights_without_label_file"], before + 1)

    def test_ppg_dalia_archive_participant_window(self):
        adapter = PpgDaliaAdapter(
            Path(self.sources["ppg_dalia"]["archive"]), self.schema,
            internal_root=self.sources["ppg_dalia"]["internal_root"],
        )
        self.assertEqual(adapter.list_participants(), [f"S{i}" for i in range(1, 16)])
        iterator = adapter.iter_participant_windows("S1", max_windows=1)
        window = next(iterator)
        iterator.close()
        gc.collect()
        expected = {"ppg": (512, 1), "accelerometer": (256, 3), "eda": (32, 1),
                    "temperature": (32, 1), "ecg": (5600, 1)}
        self.assertEqual({name: stream.data.shape for name, stream in window.modalities.items()}, expected)
        self.assertEqual(window.metadata["source_sampling_hz"], {
            "ppg": 64.0, "accelerometer": 32.0, "eda": 4.0,
            "temperature": 4.0, "ecg": 700.0,
        })
        self.assertIn("ecg", window.metadata["reference_only_modalities"])
        self.assertTrue(window.metadata["target"]["heart_rate_mask"])
        self.assertGreater(window.metadata["target"]["heart_rate_bpm"], 25)
        self.assertLess(window.metadata["target"]["heart_rate_bpm"], 240)
        self.assertAlmostEqual(window.duration_seconds, 8.0)

    def test_rpeak_detector_matches_corrected_ppg_dalia_reference(self):
        import pickle
        import zipfile

        archive_path = Path(self.sources["ppg_dalia"]["archive"])
        with zipfile.ZipFile(archive_path) as archive:
            with archive.open("PPG_FieldStudy/S1/S1.pkl") as stream:
                participant = pickle.load(stream, encoding="latin1")
        ecg = participant["signal"]["chest"]["ECG"].reshape(-1)
        detected = detect_rpeaks_chunked(ecg, sampling_rate_hz=700)
        metrics = match_peaks(participant["rpeaks"], detected, tolerance_samples=70)
        self.assertGreaterEqual(metrics["precision"], 0.95)
        self.assertGreaterEqual(metrics["recall"], 0.98)

    def test_wesad_ecg_hr_target_is_separate_from_affect_and_ecg_input(self):
        adapter = WesadAdapter(Path(self.sources["wesad"]["root"]), self.schema)
        self.assertNotIn("ecg", adapter.get_supported_modalities())
        self.assertIn("heart_rate_bpm_from_chest_ecg", adapter.get_available_reference_targets())
        iterator = adapter.iter_participant_windows(
            "S2", window_sec=8.0, overlap_sec=6.0,
            use_wrist_only=True, include_ecg_hr_target=True, max_windows=3,
        )
        windows = list(iterator)
        iterator.close()
        self.assertEqual(len(windows), 3)
        for window in windows:
            self.assertFalse(window.has_modality("ecg"))
            self.assertEqual(window.metadata["task_type"], "heart_rate_regression_reference")
            target = window.metadata["targets"]
            if target["heart_rate_mask"]:
                self.assertGreaterEqual(target["heart_rate_bpm"], 30.0)
                self.assertLessEqual(target["heart_rate_bpm"], 220.0)
            else:
                self.assertNotEqual(target["heart_rate_quality"], int(DataQuality.VALID))


if __name__ == "__main__":
    unittest.main(verbosity=2)
