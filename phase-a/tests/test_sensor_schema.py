"""
Unit Tests for Phase A Wearable Sensor Schema & Sensor Records.
Verifies schema constraints, quality states, timestamp jitter, clipping, and multi-rate windows.
"""

import unittest
from pathlib import Path
import numpy as np

import sys
# Add parent dir to sys.path to import phase-a.src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sensor_schema import SensorSchema, DataQuality, ChannelDef, ModalityDef
from src.sensor_record import SensorSample, ModalityWindow, MultimodalWindow


class TestSensorSchema(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        schema_path = Path(__file__).parent.parent / "config" / "sensor_schema.yaml"
        cls.schema = SensorSchema.load_from_yaml(schema_path)

    def test_schema_modalities_loaded(self):
        """Verify all required wearable modalities are declared in schema."""
        expected_modalities = [
            "accelerometer",
            "gyroscope",
            "ppg",
            "ecg",
            "eda",
            "temperature",
            "barometer",
            "ambient_light",
            "gps",
        ]
        for mod in expected_modalities:
            self.assertTrue(self.schema.has_modality(mod), f"Missing modality: {mod}")

    def test_sampling_rates_and_intervals(self):
        """Verify sampling rates and intervals match phase.md specs."""
        accel = self.schema.get_modality("accelerometer")
        self.assertEqual(accel.sampling_rate_hz, 50.0)
        self.assertEqual(accel.nominal_interval_us, 20000)
        self.assertEqual(len(accel.channels), 3)

        ecg = self.schema.get_modality("ecg")
        self.assertEqual(ecg.sampling_rate_hz, 250.0)
        self.assertEqual(ecg.nominal_interval_us, 4000)
        self.assertTrue(ecg.on_demand)

        eda = self.schema.get_modality("eda")
        self.assertEqual(eda.sampling_rate_hz, 4.0)
        self.assertEqual(eda.nominal_interval_us, 250000)

        temp = self.schema.get_modality("temperature")
        self.assertEqual(temp.sampling_rate_hz, 1.0)
        self.assertEqual(temp.nominal_interval_us, 1000000)

    def test_quality_enum_values(self):
        """Verify strict integer values for data quality codes."""
        self.assertEqual(int(DataQuality.VALID), 0)
        self.assertEqual(int(DataQuality.CLIPPED), 1)
        self.assertEqual(int(DataQuality.DEGRADED), 2)
        self.assertEqual(int(DataQuality.DROPPED), 3)
        self.assertEqual(int(DataQuality.SENSOR_OFF), 4)
        self.assertEqual(int(DataQuality.UNAVAILABLE), 5)

    def test_evaluate_sample_quality_clipping(self):
        """Verify values outside dynamic range are marked as CLIPPED."""
        # Accelerometer range is [-16.0, 16.0] g
        normal_vals = {"accel_x": 0.05, "accel_y": 0.98, "accel_z": -0.12}
        quality = self.schema.evaluate_sample_quality("accelerometer", normal_vals)
        self.assertEqual(quality["accel_x"], DataQuality.VALID)
        self.assertEqual(quality["accel_y"], DataQuality.VALID)
        self.assertEqual(quality["accel_z"], DataQuality.VALID)

        clipped_vals = {"accel_x": 25.0, "accel_y": 0.98, "accel_z": -0.12} # 25g exceeds 16g
        quality_clipped = self.schema.evaluate_sample_quality("accelerometer", clipped_vals)
        self.assertEqual(quality_clipped["accel_x"], DataQuality.CLIPPED)
        self.assertEqual(quality_clipped["accel_y"], DataQuality.VALID)

    def test_missing_data_states(self):
        """Verify SENSOR_OFF, UNAVAILABLE, and DROPPED states."""
        # Sensor unavailable (hardware absent in dataset)
        q_unavail = self.schema.evaluate_sample_quality("eda", {}, sensor_present=False)
        self.assertEqual(q_unavail["eda"], DataQuality.UNAVAILABLE)

        # On-demand sensor inactive
        q_off = self.schema.evaluate_sample_quality("ecg", {}, sensor_active=False)
        self.assertEqual(q_off["ecg"], DataQuality.SENSOR_OFF)

        # Channel dropped during transmission
        q_dropped = self.schema.evaluate_sample_quality("accelerometer", {"accel_x": 0.1, "accel_y": 0.2}) # missing accel_z
        self.assertEqual(q_dropped["accel_z"], DataQuality.DROPPED)

    def test_timestamp_monotonicity_and_jitter(self):
        """Verify timestamp ordering and jitter detection."""
        # Nominal interval for 50Hz is 20,000 us (15% jitter = max 3,000 us diff)
        ok, reason = self.schema.validate_timestamp_delta("accelerometer", 1020000, 1000000)
        self.assertTrue(ok)
        self.assertIsNone(reason)

        # Non-monotonic (time went backwards)
        ok_rev, reason_rev = self.schema.validate_timestamp_delta("accelerometer", 999000, 1000000)
        self.assertFalse(ok_rev)
        self.assertIn("Non-monotonic", reason_rev)

        # Severe jitter (interval 35,000 us instead of 20,000 us = 75% jitter > 15%)
        ok_jit, reason_jit = self.schema.validate_timestamp_delta("accelerometer", 1035000, 1000000)
        self.assertFalse(ok_jit)
        self.assertIn("Sampling jitter exceeded", reason_jit)

    def test_modality_window_creation_and_validation(self):
        """Verify ModalityWindow creation, rate calculation, and validation."""
        # 2-second accelerometer window @ 50 Hz = 100 samples
        N = 100
        timestamps = np.arange(0, N * 20000, 20000, dtype=np.int64)
        data = np.zeros((N, 3), dtype=np.float32)
        data[:, 1] = 0.98 # Gravity on Y
        quality_mask = np.full((N, 3), DataQuality.VALID, dtype=np.uint8)

        win = ModalityWindow(
            modality="accelerometer",
            channel_names=["accel_x", "accel_y", "accel_z"],
            timestamps_us=timestamps,
            data=data,
            quality_mask=quality_mask
        )

        self.assertEqual(win.num_samples, 100)
        self.assertEqual(win.num_channels, 3)
        self.assertAlmostEqual(win.duration_seconds, 1.98, places=2)
        self.assertAlmostEqual(win.effective_sampling_rate, 50.0, places=1)
        self.assertTrue(win.is_completely_valid())
        self.assertEqual(win.valid_fraction(), 1.0)

        # Validate against schema
        issues = win.validate(self.schema)
        self.assertEqual(len(issues), 0)

    def test_multimodal_window_container(self):
        """Verify MultimodalWindow combining multi-rate sensor windows."""
        # Accelerometer @ 50 Hz (100 samples)
        t_imu = np.arange(0, 100 * 20000, 20000, dtype=np.int64)
        d_imu = np.zeros((100, 3), dtype=np.float32)
        q_imu = np.full((100, 3), DataQuality.VALID, dtype=np.uint8)
        w_imu = ModalityWindow("accelerometer", ["accel_x", "accel_y", "accel_z"], t_imu, d_imu, q_imu)

        # EDA @ 4 Hz (8 samples in 2 seconds)
        t_eda = np.arange(0, 8 * 250000, 250000, dtype=np.int64)
        d_eda = np.full((8, 1), 2.5, dtype=np.float32) # 2.5 uS
        q_eda = np.full((8, 1), DataQuality.VALID, dtype=np.uint8)
        w_eda = ModalityWindow("eda", ["eda"], t_eda, d_eda, q_eda)

        mm_win = MultimodalWindow(
            window_id="win_001",
            start_time_us=0,
            end_time_us=2000000,
            label="WALKING"
        )
        mm_win.add_modality(w_imu)
        mm_win.add_modality(w_eda)

        self.assertEqual(len(mm_win.list_modalities()), 2)
        self.assertTrue(mm_win.has_modality("accelerometer"))
        self.assertTrue(mm_win.has_modality("eda"))
        self.assertAlmostEqual(mm_win.duration_seconds, 2.0, places=2)
        self.assertEqual(mm_win.label, "WALKING")

        # Run multimodal validation
        val_results = mm_win.validate(self.schema)
        self.assertEqual(len(val_results), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
