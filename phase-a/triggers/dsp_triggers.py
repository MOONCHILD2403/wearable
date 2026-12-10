"""
DSP Trigger Engine for Wearable Event Detection (Phase A - Step 3.2).
Implements configurable, lightweight statistical signal processing triggers:
1. Acceleration Magnitude Threshold (sudden movement / impact)
2. Motion Variance (activity transitions)
3. Gyroscope Magnitude (rotational dynamics)
4. PPG Signal Quality (optical artifact / saturation detection)
5. Heart Rate Deviation (physiological deviation from adaptive baseline)
6. EDA Change Detection (electrodermal response / sympathetic arousal)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.sensor_schema import DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow


@dataclass
class TriggerEvent:
    """Represents a detection fired by a DSP trigger."""
    trigger_name: str
    timestamp_us: int
    severity: str          # 'INFO', 'WARNING', 'CRITICAL'
    metric_value: float
    threshold_value: float
    reason: str


class BaseDSPTrigger(ABC):
    """Abstract base class for lightweight signal triggers."""

    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self.enabled = enabled

    @abstractmethod
    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        """Evaluate incoming MultimodalWindow and return TriggerEvent if fired."""
        pass


class AccelMagnitudeTrigger(BaseDSPTrigger):
    """
    Detects sudden acceleration bursts or impacts.
    Calculates 3D magnitude |a| = sqrt(ax^2 + ay^2 + az^2) and checks against threshold.
    """

    def __init__(self, threshold_g: float = 2.5, severity: str = "WARNING", enabled: bool = True):
        super().__init__("accel_magnitude", enabled)
        self.threshold_g = float(threshold_g)
        self.severity = severity

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled or not mm_window.has_modality("accelerometer"):
            return None

        acc_win = mm_window.get_modality("accelerometer")
        if acc_win.num_samples == 0:
            return None

        # Compute vector magnitude
        data = acc_win.data
        mag = np.sqrt(np.sum(data ** 2, axis=1))
        max_mag = float(np.max(mag))

        if max_mag >= self.threshold_g:
            max_idx = int(np.argmax(mag))
            ts_us = int(acc_win.timestamps_us[max_idx])
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=ts_us,
                severity=self.severity,
                metric_value=round(max_mag, 3),
                threshold_value=self.threshold_g,
                reason=f"Acceleration magnitude peak ({max_mag:.2f}g) exceeded threshold ({self.threshold_g:.2f}g)",
            )
        return None


class MotionVarianceTrigger(BaseDSPTrigger):
    """
    Detects activity transitions by monitoring rolling variance of acceleration magnitude.
    Maintains an adaptive moving average baseline to avoid hardcoded subject assumptions.
    """

    def __init__(
        self,
        sensitivity_k: float = 2.5,
        min_variance_threshold: float = 0.15,
        alpha_ema: float = 0.1,
        enabled: bool = True,
    ):
        super().__init__("motion_variance", enabled)
        self.sensitivity_k = float(sensitivity_k)
        self.min_variance_threshold = float(min_variance_threshold)
        self.alpha_ema = float(alpha_ema)
        self.baseline_var: Optional[float] = None

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled or not mm_window.has_modality("accelerometer"):
            return None

        acc_win = mm_window.get_modality("accelerometer")
        if acc_win.num_samples < 5:
            return None

        mag = np.sqrt(np.sum(acc_win.data ** 2, axis=1))
        current_var = float(np.var(mag))

        # Initialize or update exponential moving average baseline
        if self.baseline_var is None:
            self.baseline_var = current_var
            return None

        dynamic_threshold = max(self.min_variance_threshold, self.baseline_var * self.sensitivity_k)

        # Update baseline when in steady-state (not during sudden transitions)
        if current_var < dynamic_threshold:
            self.baseline_var = (1.0 - self.alpha_ema) * self.baseline_var + self.alpha_ema * current_var

        if current_var >= dynamic_threshold:
            mid_ts = int(acc_win.timestamps_us[len(acc_win.timestamps_us) // 2])
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=mid_ts,
                severity="INFO",
                metric_value=round(current_var, 4),
                threshold_value=round(dynamic_threshold, 4),
                reason=f"Motion variance transition ({current_var:.3f}g^2) exceeded baseline ({self.baseline_var:.3f}g^2)",
            )
        return None


class GyroMagnitudeTrigger(BaseDSPTrigger):
    """
    Detects high rotational movement or rapid limb angular velocity.
    Calculates |omega| = sqrt(gx^2 + gy^2 + gz^2) in deg/s.
    """

    def __init__(self, threshold_deg_s: float = 250.0, enabled: bool = True):
        super().__init__("gyro_magnitude", enabled)
        self.threshold_deg_s = float(threshold_deg_s)

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled or not mm_window.has_modality("gyroscope"):
            return None

        gyro_win = mm_window.get_modality("gyroscope")
        if gyro_win.num_samples == 0:
            return None

        mag = np.sqrt(np.sum(gyro_win.data ** 2, axis=1))
        max_mag = float(np.max(mag))

        if max_mag >= self.threshold_deg_s:
            max_idx = int(np.argmax(mag))
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=int(gyro_win.timestamps_us[max_idx]),
                severity="WARNING",
                metric_value=round(max_mag, 1),
                threshold_value=self.threshold_deg_s,
                reason=f"Rotational velocity peak ({max_mag:.1f} deg/s) exceeded limit ({self.threshold_deg_s:.1f} deg/s)",
            )
        return None


class PpgSignalQualityTrigger(BaseDSPTrigger):
    """
    Detects degraded optical readings, motion corruption, or optical sensor saturation.
    Triggers if a window has high clipping or severe artifact fraction.
    """

    def __init__(self, max_unreliable_ratio: float = 0.20, enabled: bool = True):
        super().__init__("ppg_quality", enabled)
        self.max_unreliable_ratio = float(max_unreliable_ratio)

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled or not mm_window.has_modality("ppg"):
            return None

        ppg_win = mm_window.get_modality("ppg")
        if ppg_win.num_samples == 0:
            return None

        # Check mask for clipped or degraded samples
        mask = ppg_win.quality_mask
        unreliable_count = np.sum((mask == DataQuality.CLIPPED) | (mask == DataQuality.DEGRADED) | (mask == DataQuality.DROPPED))
        ratio = float(unreliable_count / mask.size)

        if ratio >= self.max_unreliable_ratio:
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=int(ppg_win.timestamps_us[0]),
                severity="WARNING",
                metric_value=round(ratio, 3),
                threshold_value=self.max_unreliable_ratio,
                reason=f"PPG optical quality degraded ({ratio*100:.1f}% unreliable samples)",
            )
        return None


class HeartRateDeviationTrigger(BaseDSPTrigger):
    """
    Detects sudden physiological spikes or drops from adaptive individual baseline.
    Tracks Exponential Moving Average of heart rate.
    """

    def __init__(self, delta_bpm_threshold: float = 25.0, alpha_ema: float = 0.05, enabled: bool = True):
        super().__init__("heart_rate_deviation", enabled)
        self.delta_bpm_threshold = float(delta_bpm_threshold)
        self.alpha_ema = float(alpha_ema)
        self.baseline_hr: Optional[float] = None

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled:
            return None

        # Heart rate can be in heart_rate modality or metadata/HR column
        hr_val: Optional[float] = None
        ts_us: int = mm_window.start_time_us

        if mm_window.has_modality("heart_rate"):
            hr_win = mm_window.get_modality("heart_rate")
            if hr_win.num_samples > 0:
                hr_val = float(np.mean(hr_win.data))
                ts_us = int(hr_win.timestamps_us[0])
        elif "heart_rate" in mm_window.metadata:
            hr_val = float(mm_window.metadata["heart_rate"])

        if hr_val is None or np.isnan(hr_val):
            return None

        if self.baseline_hr is None:
            self.baseline_hr = hr_val
            return None

        delta = abs(hr_val - self.baseline_hr)
        # Update baseline
        self.baseline_hr = (1.0 - self.alpha_ema) * self.baseline_hr + self.alpha_ema * hr_val

        if delta >= self.delta_bpm_threshold:
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=ts_us,
                severity="CRITICAL" if delta > 40.0 else "WARNING",
                metric_value=round(hr_val, 1),
                threshold_value=round(self.delta_bpm_threshold, 1),
                reason=f"Heart rate deviation ({hr_val:.1f} BPM, delta={delta:.1f}) exceeded threshold",
            )
        return None


class EdaChangeTrigger(BaseDSPTrigger):
    """
    Detects significant electrodermal conductance slope (phasic arousal/stress response).
    Monitors d(EDA)/dt rate of change.
    """

    def __init__(self, slope_threshold_uS_s: float = 0.5, enabled: bool = True):
        super().__init__("eda_change", enabled)
        self.slope_threshold = float(slope_threshold_uS_s)

    def evaluate(self, mm_window: MultimodalWindow) -> Optional[TriggerEvent]:
        if not self.enabled or not mm_window.has_modality("eda"):
            return None

        eda_win = mm_window.get_modality("eda")
        if eda_win.num_samples < 2:
            return None

        eda_vals = eda_win.data.flatten()
        dt_sec = eda_win.duration_seconds
        if dt_sec <= 0:
            return None

        delta_eda = eda_vals[-1] - eda_vals[0]
        slope = delta_eda / dt_sec

        if slope >= self.slope_threshold:
            return TriggerEvent(
                trigger_name=self.name,
                timestamp_us=int(eda_win.timestamps_us[-1]),
                severity="INFO",
                metric_value=round(float(slope), 3),
                threshold_value=self.slope_threshold,
                reason=f"Phasic EDA conductance rise ({slope:.2f} uS/s) exceeded trigger threshold",
            )
        return None


class DSPTriggerEngine:
    """
    Composite DSP Trigger Engine coordinating all active signal detection algorithms.
    """

    def __init__(self, triggers: Optional[List[BaseDSPTrigger]] = None):
        if triggers is None:
            self.triggers = [
                AccelMagnitudeTrigger(),
                MotionVarianceTrigger(),
                GyroMagnitudeTrigger(),
                PpgSignalQualityTrigger(),
                HeartRateDeviationTrigger(),
                EdaChangeTrigger(),
            ]
        else:
            self.triggers = list(triggers)

    def evaluate_window(self, mm_window: MultimodalWindow) -> List[TriggerEvent]:
        """Evaluate all active triggers on the incoming window."""
        fired_events: List[TriggerEvent] = []
        for trig in self.triggers:
            if trig.enabled:
                evt = trig.evaluate(mm_window)
                if evt is not None:
                    fired_events.append(evt)
        return fired_events
