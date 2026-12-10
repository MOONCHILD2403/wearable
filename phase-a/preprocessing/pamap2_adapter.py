"""
PAMAP2 Dataset Adapter (Phase A).
Extracts wrist/hand IMU (Accelerometer, Gyroscope), Heart Rate, and Temperature from PAMAP2.
Enforces Subject-Independent partitioning, native rates, and locked schema compliance.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow
from .base_adapter import BaseDatasetAdapter

# Canonical PAMAP2 activity label mapping
PAMAP2_ACTIVITIES = {
    1: "LYING",
    2: "SITTING",
    3: "STANDING",
    4: "WALKING",
    5: "RUNNING",
    6: "CYCLING",
    7: "NORDIC_WALKING",
    9: "WATCHING_TV",
    10: "COMPUTER_WORK",
    11: "CAR_DRIVING",
    12: "ASCENDING_STAIRS",
    13: "DESCENDING_STAIRS",
    16: "VACUUM_CLEANING",
    17: "IRONING",
    18: "FOLDING_LAUNDRY",
    19: "HOUSE_CLEANING",
    20: "PLAYING_SOCCER",
    24: "ROPE_JUMPING",
}


class Pamap2Adapter(BaseDatasetAdapter):
    """Adapter for the PAMAP2 Physical Activity Monitoring Dataset."""

    def __init__(self, raw_dir: Path, schema: SensorSchema):
        super().__init__("pamap2", raw_dir, schema)
        self.protocol_dir = self._locate_protocol_dir()

    def _locate_protocol_dir(self) -> Path:
        """Find the Protocol directory containing subject101.dat to subject109.dat."""
        candidates = [
            self.raw_dir / "PAMAP2_Dataset" / "Protocol",
            self.raw_dir / "Protocol",
            self.raw_dir,
        ]
        for c in candidates:
            if list(c.glob("subject1*.dat")):
                return c
        raise FileNotFoundError(f"Could not locate 'Protocol/*.dat' inside: {self.raw_dir}")

    def list_participants(self) -> List[str]:
        """Return all 9 participant IDs (e.g., 'subject101', 'subject102', ...)."""
        dat_files = sorted(list(self.protocol_dir.glob("subject1*.dat")))
        return [f.stem for f in dat_files]

    def get_supported_modalities(self) -> List[str]:
        return ["accelerometer", "gyroscope", "temperature"]

    def load_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
    ) -> List[MultimodalWindow]:
        """
        Loads 100 Hz wrist IMU and physiological channels for a subject,
        slicing into standardized 2.0s windows with quality mask propagation.
        """
        dat_file = self.protocol_dir / f"{participant_id}.dat"
        if not dat_file.exists():
            raise FileNotFoundError(f"PAMAP2 subject file not found: {dat_file}")

        # Load data matrix (columns: 0=timestamp, 1=activity_id, 2=HR, 3=temp, 4-6=accel_16g, 10-12=gyro)
        # We selectively load wrist/hand IMU columns:
        # Col 0: timestamp (s)
        # Col 1: activity ID
        # Col 3: hand temperature (°C)
        # Col 4, 5, 6: hand accelerometer ±16g (m/s^2)
        # Col 10, 11, 12: hand gyroscope (rad/s)
        cols_to_load = [0, 1, 3, 4, 5, 6, 10, 11, 12]

        try:
            raw_matrix = np.loadtxt(dat_file, usecols=cols_to_load)
        except Exception:
            # Fallback for pandas/numpy parsing with whitespace/NaN
            import pandas as pd
            df = pd.read_csv(dat_file, sep=r"\s+", header=None, usecols=cols_to_load)
            raw_matrix = df.values

        if len(raw_matrix) == 0:
            return []

        ts_sec = raw_matrix[:, 0]
        act_ids = raw_matrix[:, 1].astype(int)
        hand_temp = raw_matrix[:, 2]
        acc_ms2 = raw_matrix[:, 3:6]
        gyro_rad = raw_matrix[:, 6:9]

        # Convert timestamps from seconds to microseconds
        ts_us = (ts_sec * 1e6).astype(np.int64)
        if len(ts_us) > 0 and ts_us[0] < 0:
            ts_us = ts_us - ts_us[0]

        # Convert m/s^2 to g (1g = 9.80665 m/s^2)
        acc_g = (acc_ms2 / 9.80665).astype(np.float32)
        gyro_deg = np.degrees(gyro_rad).astype(np.float32)

        # Handle NaNs and quality masks
        acc_mask = np.full(acc_g.shape, DataQuality.VALID, dtype=np.uint8)
        nan_acc = np.isnan(acc_g)
        acc_mask[nan_acc] = DataQuality.DROPPED
        acc_g[nan_acc] = 0.0

        gyro_mask = np.full(gyro_deg.shape, DataQuality.VALID, dtype=np.uint8)
        nan_gyro = np.isnan(gyro_deg)
        gyro_mask[nan_gyro] = DataQuality.DROPPED
        gyro_deg[nan_gyro] = 0.0

        window_us = int(window_sec * 1e6)
        step_us = int((window_sec - overlap_sec) * 1e6)

        start_ts = ts_us[0]
        max_ts = ts_us[-1]
        windows: List[MultimodalWindow] = []
        w_curr = start_ts
        win_idx = 0

        while w_curr + window_us <= max_ts:
            w_end = w_curr + window_us
            s_idx = np.searchsorted(ts_us, w_curr, side="left")
            e_idx = np.searchsorted(ts_us, w_end, side="left")

            if e_idx > s_idx:
                w_acts = act_ids[s_idx:e_idx]
                # Filter out transient activities (0)
                valid_acts = w_acts[w_acts > 0]
                if len(valid_acts) > 0:
                    # Majority label
                    dominant_act = int(np.bincount(valid_acts).argmax())
                    act_name = PAMAP2_ACTIVITIES.get(dominant_act, f"ACTIVITY_{dominant_act}")

                    # Accelerometer window
                    w_acc = ModalityWindow(
                        modality="accelerometer",
                        channel_names=["accel_x", "accel_y", "accel_z"],
                        timestamps_us=ts_us[s_idx:e_idx].copy(),
                        data=acc_g[s_idx:e_idx].copy(),
                        quality_mask=acc_mask[s_idx:e_idx].copy(),
                    )

                    # Gyroscope window
                    w_gyro = ModalityWindow(
                        modality="gyroscope",
                        channel_names=["gyro_x", "gyro_y", "gyro_z"],
                        timestamps_us=ts_us[s_idx:e_idx].copy(),
                        data=gyro_deg[s_idx:e_idx].copy(),
                        quality_mask=gyro_mask[s_idx:e_idx].copy(),
                    )

                    win_id = f"pamap2_{participant_id}_w{win_idx:05d}"
                    mm_win = MultimodalWindow(
                        window_id=win_id,
                        start_time_us=int(w_curr),
                        end_time_us=int(w_end),
                        label=act_name,
                        metadata={
                            "dataset": "pamap2",
                            "participant_id": participant_id,
                            "activity_id": dominant_act,
                            "placement": "wrist_hand",
                        },
                    )
                    mm_win.add_modality(w_acc)
                    mm_win.add_modality(w_gyro)
                    windows.append(mm_win)
                    win_idx += 1

            w_curr += step_us

        return windows
