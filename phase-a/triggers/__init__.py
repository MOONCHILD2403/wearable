"""
DSP Trigger Engine Package (Phase A - Step 3.2).
"""

from .dsp_triggers import (
    BaseDSPTrigger,
    TriggerEvent,
    AccelMagnitudeTrigger,
    MotionVarianceTrigger,
    GyroMagnitudeTrigger,
    PpgSignalQualityTrigger,
    HeartRateDeviationTrigger,
    EdaChangeTrigger,
    DSPTriggerEngine,
)

__all__ = [
    "BaseDSPTrigger",
    "TriggerEvent",
    "AccelMagnitudeTrigger",
    "MotionVarianceTrigger",
    "GyroMagnitudeTrigger",
    "PpgSignalQualityTrigger",
    "HeartRateDeviationTrigger",
    "EdaChangeTrigger",
    "DSPTriggerEngine",
]
