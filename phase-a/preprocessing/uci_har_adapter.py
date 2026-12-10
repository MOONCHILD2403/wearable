"""
UCI HAR Dataset Adapter (Phase A).
Extracts tri-axial Accelerometer and Gyroscope sensor streams from UCI HAR recordings.
Enforces Subject-Independent partitioning, native 50 Hz rate, and locked schema compliance.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow
from .base_adapter import BaseDatasetAdapter

# Canonical UCI HAR activity label dictionary
UCI_HAR_ACTIVITIES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


class UciHarAdapter(BaseDatasetAdapter):
    """Adapter for the UCI Human Activity Recognition Dataset."""

    def __init__(self, raw_dir: Path, schema: SensorSchema):
        super().__init__("uci_har", raw_dir, schema)
        self.dataset_root = self._locate_dataset_root()

    def _locate_dataset_root(self) -> Path:
        """Find the root directory containing train and test folders."""
        candidates = [
            self.raw_dir / "UCI HAR Dataset",
            self.raw_dir,
        ]
        for c in candidates:
            if (c / "train").exists() and (c / "test").exists():
                return c
        raise FileNotFoundError(f"Could not locate 'train' and 'test' folders inside: {self.raw_dir}")

    def list_participants(self) -> List[str]:
        """Return all 30 participant IDs (e.g., 'sub_01', 'sub_02', ...)."""
        subject_files = [
            self.dataset_root / "train" / "subject_train.txt",
            self.dataset_root / "test" / "subject_test.txt",
        ]
        all_subjects = set()
        for sf in subject_files:
            if sf.exists():
                with open(sf, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            all_subjects.add(f"sub_{int(line):02d}")
        return sorted(list(all_subjects))

    def get_supported_modalities(self) -> List[str]:
        return ["accelerometer", "gyroscope"]

    def load_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
    ) -> List[MultimodalWindow]:
        """
        Loads 50 Hz accelerometer and gyroscope windows for the specified participant.
        Trims 128-sample raw windows to target 100 samples (2.0s @ 50 Hz).
        """
        sub_num = int(participant_id.replace("sub_", ""))
        windows: List[MultimodalWindow] = []

        # Target sample count for 2.0s @ 50 Hz
        target_samples = int(window_sec * 50.0) # 100 samples

        for split in ["train", "test"]:
            split_dir = self.dataset_root / split
            sub_file = split_dir / f"subject_{split}.txt"
            y_file = split_dir / f"y_{split}.txt"
            signals_dir = split_dir / "Inertial Signals"

            if not sub_file.exists() or not signals_dir.exists():
                continue

            # Load subject mapping and labels
            subjects = np.loadtxt(sub_file, dtype=int)
            labels = np.loadtxt(y_file, dtype=int)

            match_indices = np.where(subjects == sub_num)[0]
            if len(match_indices) == 0:
                continue

            # Load 3-axis accelerometer and gyroscope arrays
            acc_x = np.loadtxt(signals_dir / f"total_acc_x_{split}.txt")[match_indices]
            acc_y = np.loadtxt(signals_dir / f"total_acc_y_{split}.txt")[match_indices]
            acc_z = np.loadtxt(signals_dir / f"total_acc_z_{split}.txt")[match_indices]

            gyro_x = np.loadtxt(signals_dir / f"body_gyro_x_{split}.txt")[match_indices]
            gyro_y = np.loadtxt(signals_dir / f"body_gyro_y_{split}.txt")[match_indices]
            gyro_z = np.loadtxt(signals_dir / f"body_gyro_z_{split}.txt")[match_indices]

            sub_labels = labels[match_indices]

            for w_idx in range(len(match_indices)):
                act_code = int(sub_labels[w_idx])
                act_name = UCI_HAR_ACTIVITIES.get(act_code, f"ACTIVITY_{act_code}")

                # Slice first 100 samples (2.0s @ 50 Hz)
                ax = acc_x[w_idx, :target_samples]
                ay = acc_y[w_idx, :target_samples]
                az = acc_z[w_idx, :target_samples]

                # Convert rad/s to deg/s for schema consistency (1 rad = 57.2958 deg)
                gx = np.degrees(gyro_x[w_idx, :target_samples])
                gy = np.degrees(gyro_y[w_idx, :target_samples])
                gz = np.degrees(gyro_z[w_idx, :target_samples])

                imu_data = np.stack([ax, ay, az], axis=1) # (100, 3)
                gyro_data = np.stack([gx, gy, gz], axis=1) # (100, 3)

                # Synthetic monotonic timestamps for window at 50 Hz (20 ms interval)
                base_time_us = int(w_idx * (window_sec - overlap_sec) * 1e6)
                ts_us = np.arange(base_time_us, base_time_us + target_samples * 20000, 20000, dtype=np.int64)

                # Quality masks
                acc_mask = np.full((target_samples, 3), DataQuality.VALID, dtype=np.uint8)
                gyro_mask = np.full((target_samples, 3), DataQuality.VALID, dtype=np.uint8)

                w_acc = ModalityWindow(
                    modality="accelerometer",
                    channel_names=["accel_x", "accel_y", "accel_z"],
                    timestamps_us=ts_us,
                    data=imu_data,
                    quality_mask=acc_mask,
                )

                w_gyro = ModalityWindow(
                    modality="gyroscope",
                    channel_names=["gyro_x", "gyro_y", "gyro_z"],
                    timestamps_us=ts_us,
                    data=gyro_data,
                    quality_mask=gyro_mask,
                )

                win_id = f"uci_har_{participant_id}_w{len(windows):05d}"
                mm_win = MultimodalWindow(
                    window_id=win_id,
                    start_time_us=int(ts_us[0]),
                    end_time_us=int(ts_us[-1] + 20000),
                    label=act_name,
                    metadata={
                        "dataset": "uci_har",
                        "participant_id": participant_id,
                        "activity_id": act_code,
                        "placement": "waist",
                    },
                )
                mm_win.add_modality(w_acc)
                mm_win.add_modality(w_gyro)
                windows.append(mm_win)

        return windows
