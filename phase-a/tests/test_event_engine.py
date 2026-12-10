"""
Comprehensive Unit & Integration Test Suite for Event-Driven Sensing Engine (Phase A - Step 3.5).
Tests:
1. Circular buffer 20-second rolling capacity and memory eviction.
2. Context extraction: 5-second pre-event and 2-second post-event spans.
3. Correctness of all 6 DSP triggers.
4. Event merging and cooldown deduplication.
5. Handling of missing / clipped / degraded sensor streams.
6. Transmission policy benchmark and metric tracking.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

# Ensure phase-a root is in python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow
from buffering.circular_buffer import WearableCircularBuffer, CircularModalityBuffer
from buffering.event_queue import EventQueue, CapturedEvent
from buffering.transmission_policy import TransmissionBenchmark, TransmissionReport
from triggers.dsp_triggers import (
    AccelMagnitudeTrigger,
    MotionVarianceTrigger,
    GyroMagnitudeTrigger,
    PpgSignalQualityTrigger,
    HeartRateDeviationTrigger,
    EdaChangeTrigger,
    DSPTriggerEngine,
)
from engine.event_manager import EventDrivenSensingEngine


class TestEventDrivenSensingEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        schema_path = Path(__file__).parent.parent / "config" / "sensor_schema.yaml"
        cls.schema = SensorSchema.load_from_yaml(schema_path)

    def _create_mock_window(
        self,
        start_sec: float,
        duration_sec: float = 2.0,
        accel_val: float = 0.98,
        gyro_val: float = 10.0,
        hr_val: float = 70.0,
        eda_val: float = 2.0,
        ppg_val: float = 1000.0,
        ppg_quality: DataQuality = DataQuality.VALID,
    ) -> MultimodalWindow:
        """Helper to create synchronized 2-second MultimodalWindow with specified signal values."""
        start_us = int(start_sec * 1e6)
        end_us = int((start_sec + duration_sec) * 1e6)

        # 50 Hz IMU (100 samples)
        n_imu = int(duration_sec * 50.0)
        ts_imu = np.arange(start_us, start_us + n_imu * 20000, 20000, dtype=np.int64)
        d_acc = np.zeros((n_imu, 3), dtype=np.float32)
        d_acc[:, 1] = accel_val
        q_acc = np.full((n_imu, 3), DataQuality.VALID, dtype=np.uint8)
        w_acc = ModalityWindow("accelerometer", ["accel_x", "accel_y", "accel_z"], ts_imu, d_acc, q_acc)

        d_gyro = np.full((n_imu, 3), gyro_val, dtype=np.float32)
        q_gyro = np.full((n_imu, 3), DataQuality.VALID, dtype=np.uint8)
        w_gyro = ModalityWindow("gyroscope", ["gyro_x", "gyro_y", "gyro_z"], ts_imu, d_gyro, q_gyro)

        # 4 Hz EDA (8 samples)
        n_eda = int(duration_sec * 4.0)
        ts_eda = np.arange(start_us, start_us + n_eda * 250000, 250000, dtype=np.int64)
        d_eda = np.full((n_eda, 1), eda_val, dtype=np.float32)
        q_eda = np.full((n_eda, 1), DataQuality.VALID, dtype=np.uint8)
        w_eda = ModalityWindow("eda", ["eda"], ts_eda, d_eda, q_eda)

        # 50 Hz PPG (100 samples)
        d_ppg = np.full((n_imu, 1), ppg_val, dtype=np.float32)
        q_ppg = np.full((n_imu, 1), ppg_quality, dtype=np.uint8)
        w_ppg = ModalityWindow("ppg", ["ppg_green1"], ts_imu, d_ppg, q_ppg)

        mm = MultimodalWindow(
            window_id=f"win_{int(start_sec)}",
            start_time_us=start_us,
            end_time_us=end_us,
            label="NORMAL",
            metadata={"heart_rate": hr_val},
        )
        mm.add_modality(w_acc)
        mm.add_modality(w_gyro)
        mm.add_modality(w_eda)
        mm.add_modality(w_ppg)
        return mm

    def test_circular_buffer_capacity_and_eviction(self):
        """Verify circular buffer maintains at most 20 seconds and evicts older data."""
        cbuf = WearableCircularBuffer(self.schema, max_duration_sec=20.0)

        # Ingest 25 seconds of continuous 2-second windows (stepping by 1 second)
        for t in range(25):
            win = self._create_mock_window(start_sec=float(t), duration_sec=2.0)
            cbuf.ingest_multimodal_window(win)

        acc_buf = cbuf.buffers["accelerometer"]
        # Buffer should span roughly 20 seconds, NOT 25 seconds
        self.assertLessEqual(acc_buf.duration_seconds, 20.5)
        self.assertGreaterEqual(acc_buf.duration_seconds, 19.0)

        # Memory should be well within nRF52840's 256 KB RAM limit
        summary = cbuf.get_summary()
        self.assertLess(summary["total_ram_kb"], 150.0, "Circular buffer memory should be < 150 KB (well within 256 KB RAM)")
        self.assertAlmostEqual(summary["utilization_percent"], 100.0, delta=5.0)

    def test_pre_post_event_context_capture(self):
        """Verify event context extracts exactly 5s pre-event + 2s post-event (7s span)."""
        cbuf = WearableCircularBuffer(self.schema, max_duration_sec=20.0)

        # Feed 10 seconds of data (0 to 10s)
        for t in range(10):
            win = self._create_mock_window(start_sec=float(t), duration_sec=2.0)
            cbuf.ingest_multimodal_window(win)

        # Trigger event at T = 6.0 seconds
        event_ts = int(6.0 * 1e6)
        context = cbuf.extract_event_context(
            event_timestamp_us=event_ts,
            pre_event_sec=5.0,
            post_event_sec=2.0,
            event_id="EVT_TEST",
        )

        self.assertIsNotNone(context)
        # Expected span: [6s - 5s, 6s + 2s] = [1s, 8s] -> 7.0 seconds duration
        self.assertAlmostEqual(context.duration_seconds, 7.0, places=1)
        self.assertEqual(context.start_time_us, int(1.0 * 1e6))
        self.assertEqual(context.end_time_us, int(8.0 * 1e6))

        # Check sample count for accelerometer: 7.0s @ 50 Hz = ~350 samples
        acc_context = context.get_modality("accelerometer")
        self.assertAlmostEqual(acc_context.num_samples, 350, delta=5)

    def test_dsp_triggers_correctness(self):
        """Verify each of the 6 DSP triggers fires under expected physiological/motion conditions."""
        # 1. Acceleration Magnitude Trigger
        acc_trig = AccelMagnitudeTrigger(threshold_g=2.5)
        normal_win = self._create_mock_window(0.0, accel_val=0.98)
        self.assertIsNone(acc_trig.evaluate(normal_win))

        spike_win = self._create_mock_window(1.0, accel_val=3.2) # Impact / sudden shock
        evt_acc = acc_trig.evaluate(spike_win)
        self.assertIsNotNone(evt_acc)
        self.assertEqual(evt_acc.trigger_name, "accel_magnitude")
        self.assertGreaterEqual(evt_acc.metric_value, 2.5)

        # 2. Gyroscope Magnitude Trigger
        gyro_trig = GyroMagnitudeTrigger(threshold_deg_s=250.0)
        self.assertIsNone(gyro_trig.evaluate(normal_win))

        spin_win = self._create_mock_window(2.0, gyro_val=320.0) # Rapid rotation
        evt_gyro = gyro_trig.evaluate(spin_win)
        self.assertIsNotNone(evt_gyro)
        self.assertEqual(evt_gyro.trigger_name, "gyro_magnitude")

        # 3. Motion Variance Trigger (transition detection)
        var_trig = MotionVarianceTrigger(sensitivity_k=2.0, min_variance_threshold=0.1)
        # Train baseline with low variance
        for _ in range(5):
            var_trig.evaluate(normal_win)

        # Dynamic movement window with high variance
        dyn_win = self._create_mock_window(3.0)
        acc_mod = dyn_win.get_modality("accelerometer")
        acc_mod.data[:, 0] = np.sin(np.linspace(0, 10, len(acc_mod.data))) * 2.0
        evt_var = var_trig.evaluate(dyn_win)
        self.assertIsNotNone(evt_var)
        self.assertEqual(evt_var.trigger_name, "motion_variance")

        # 4. Heart Rate Deviation Trigger
        hr_trig = HeartRateDeviationTrigger(delta_bpm_threshold=25.0)
        hr_win_normal = self._create_mock_window(4.0, hr_val=70.0)
        hr_trig.evaluate(hr_win_normal) # establish 70 bpm baseline

        hr_spike_win = self._create_mock_window(5.0, hr_val=110.0) # +40 bpm spike
        evt_hr = hr_trig.evaluate(hr_spike_win)
        self.assertIsNotNone(evt_hr)
        self.assertEqual(evt_hr.trigger_name, "heart_rate_deviation")

        # 5. EDA Change Trigger
        eda_trig = EdaChangeTrigger(slope_threshold_uS_s=0.5)
        eda_win = self._create_mock_window(6.0)
        # Inject steep conductance rise (+2.0 uS across 2.0s = 1.0 uS/s > 0.5)
        eda_mod = eda_win.get_modality("eda")
        eda_mod.data[:, 0] = np.linspace(1.0, 3.0, len(eda_mod.data))
        evt_eda = eda_trig.evaluate(eda_win)
        self.assertIsNotNone(evt_eda)
        self.assertEqual(evt_eda.trigger_name, "eda_change")

        # 6. PPG Signal Quality Trigger
        ppg_trig = PpgSignalQualityTrigger(max_unreliable_ratio=0.20)
        self.assertIsNone(ppg_trig.evaluate(normal_win))

        degraded_win = self._create_mock_window(7.0, ppg_quality=DataQuality.CLIPPED)
        evt_ppg = ppg_trig.evaluate(degraded_win)
        self.assertIsNotNone(evt_ppg)
        self.assertEqual(evt_ppg.trigger_name, "ppg_quality")

    def test_event_merging_and_cooldown(self):
        """Verify triggers occurring within cooldown period are merged rather than duplicated."""
        engine = EventDrivenSensingEngine(self.schema, event_cooldown_sec=2.0)

        # Normal window
        w0 = self._create_mock_window(0.0)
        engine.ingest_window(w0)

        # Window 1: High accel spike (triggers event)
        w1 = self._create_mock_window(1.0, accel_val=3.5)
        events_1 = engine.ingest_window(w1)
        self.assertEqual(len(events_1), 1)
        self.assertEqual(engine.event_counter, 1)

        # Window 2: Occurs 0.5s later (within 2.0s cooldown) with gyro spike
        w2 = self._create_mock_window(1.5, gyro_val=400.0)
        events_2 = engine.ingest_window(w2)

        # Cooldown must prevent duplicate event; should merge
        self.assertEqual(len(events_2), 0)
        self.assertEqual(engine.event_counter, 1, "Duplicate event created inside cooldown period!")

    def test_missing_and_invalid_data_handling(self):
        """Ensure trigger engine cleanly handles missing modalities without exceptions."""
        engine = EventDrivenSensingEngine(self.schema)

        # Window containing ONLY accelerometer (missing gyro, eda, ppg)
        ts_imu = np.arange(0, 100 * 20000, 20000, dtype=np.int64)
        d_acc = np.full((100, 3), 0.98, dtype=np.float32)
        q_acc = np.full((100, 3), DataQuality.VALID, dtype=np.uint8)
        w_acc = ModalityWindow("accelerometer", ["accel_x", "accel_y", "accel_z"], ts_imu, d_acc, q_acc)

        sparse_mm = MultimodalWindow("sparse_01", 0, 2000000)
        sparse_mm.add_modality(w_acc)

        # Should execute all 6 triggers without throwing KeyError / AttributeError
        events = engine.ingest_window(sparse_mm)
        self.assertEqual(len(events), 0)

    def test_transmission_policies_benchmark(self):
        """Verify transmission metrics across Continuous, Periodic Batching, Threshold, and DSP."""
        engine = EventDrivenSensingEngine(self.schema)
        benchmark = TransmissionBenchmark(engine, batch_size=5, simple_threshold_g=2.5)

        # Generate 20 windows (20 seconds), with 2 bursts of movement
        windows = []
        for t in range(20):
            # Bursts at t=5 and t=14
            acc_val = 3.5 if t in (5, 14) else 0.98
            windows.append(self._create_mock_window(float(t), accel_val=acc_val))

        reports = benchmark.run_benchmark(windows)

        cont = reports["continuous"]
        batch = reports["periodic_batching"]
        thresh = reports["threshold_triggered"]
        dsp = reports["dsp_triggered"]

        # 1. Continuous transmits all 20 windows with 20 radio wakeups
        self.assertEqual(cont.windows_transmitted, 20)
        self.assertEqual(cont.radio_wakeups, 20)

        # 2. Periodic batching transmits all windows but groups wakeups (20 / 5 = 4 wakeups)
        self.assertEqual(batch.windows_transmitted, 20)
        self.assertEqual(batch.radio_wakeups, 4)
        self.assertEqual(batch.radio_wakeup_reduction_pct, 80.0)

        # 3. Threshold and DSP triggered only fire on the 2 spikes
        self.assertLess(thresh.windows_transmitted, 5)
        self.assertGreater(thresh.payload_reduction_pct, 75.0)

        # 4. DSP triggered produces massive radio and payload savings
        self.assertGreater(dsp.payload_reduction_pct, 60.0)
        self.assertGreater(dsp.radio_wakeup_reduction_pct, 75.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
