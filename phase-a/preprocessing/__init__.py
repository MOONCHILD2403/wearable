"""
Dataset Preprocessing and Adapters for Phase A.
"""

from .base_adapter import BaseDatasetAdapter
from .uci_har_adapter import UciHarAdapter
from .pamap2_adapter import Pamap2Adapter
from .wesad_adapter import WesadAdapter
from .windowing import slice_into_modality_windows
from .alignment import align_multi_rate_streams

__all__ = [
    "BaseDatasetAdapter",
    "UciHarAdapter",
    "Pamap2Adapter",
    "WesadAdapter",
    "slice_into_modality_windows",
    "align_multi_rate_streams",
]
