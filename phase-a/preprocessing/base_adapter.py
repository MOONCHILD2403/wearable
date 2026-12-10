"""
Base Dataset Adapter Architecture (Phase A).
Defines the standard abstract contract for dataset adapters (UCI HAR, PAMAP2, WESAD).
Enforces:
1. Subject-independent train/test splitting (Rule A)
2. Native sampling rate preservation (Rule B)
3. Source dataset and participant provenance tracking (Rule C)
4. No fabrication of missing modalities (Rule D)
5. Distinct task label separation (Rule E)
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import MultimodalWindow


class BaseDatasetAdapter(ABC):
    """Abstract base class for all wearable dataset adapters."""

    def __init__(self, dataset_name: str, raw_dir: Path, schema: SensorSchema):
        self.dataset_name = dataset_name
        self.raw_dir = Path(raw_dir)
        self.schema = schema

        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Raw dataset directory not found: {self.raw_dir}")

    @abstractmethod
    def list_participants(self) -> List[str]:
        """Return list of distinct participant / subject identifiers."""
        pass

    @abstractmethod
    def get_supported_modalities(self) -> List[str]:
        """Return list of modalities present in this dataset."""
        pass

    @abstractmethod
    def load_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
    ) -> List[MultimodalWindow]:
        """
        Load continuous recordings for a participant and slice into standardized
        2-second MultimodalWindow records.
        """
        pass

    def train_test_split_by_subject(
        self,
        test_ratio: float = 0.2,
        seed: int = 42,
    ) -> Tuple[List[str], List[str]]:
        """
        Subject-Independent Train/Test Split (Rule A).
        Splits participants into disjoint sets so no participant's data
        appears in both training and test partitions.
        """
        participants = sorted(self.list_participants())
        if not participants:
            return [], []

        rng = np.random.RandomState(seed)
        shuffled = participants.copy()
        rng.shuffle(shuffled)

        num_test = max(1, int(round(len(participants) * test_ratio)))
        test_subjects = sorted(shuffled[:num_test])
        train_subjects = sorted(shuffled[num_test:])

        return train_subjects, test_subjects

    def get_metadata(self) -> Dict[str, Any]:
        """Return dataset provenance, modal capabilities, and participant roster."""
        participants = self.list_participants()
        train_sub, test_sub = self.train_test_split_by_subject()
        return {
            "dataset_name": self.dataset_name,
            "raw_dir": str(self.raw_dir),
            "modalities": self.get_supported_modalities(),
            "total_participants": len(participants),
            "participants": participants,
            "train_participants": train_sub,
            "test_participants": test_sub,
        }
