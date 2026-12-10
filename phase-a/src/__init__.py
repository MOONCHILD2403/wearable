"""
Phase A: Multimodal Wearable Intelligence Data Pipeline & Models.
"""

from .sensor_schema import SensorSchema, DataQuality, ChannelDef, ModalityDef
from .sensor_record import SensorSample, ModalityWindow, MultimodalWindow

__all__ = [
    "SensorSchema",
    "DataQuality",
    "ChannelDef",
    "ModalityDef",
    "SensorSample",
    "ModalityWindow",
    "MultimodalWindow",
]
