"""
WESAD Dataset Adapter (Phase A).
Extracts wrist-worn Empatica E4 signals (BVP/PPG, EDA, Skin Temperature, Accelerometer)
and chest RespiBAN signals (ECG, Respiration) from WESAD recordings.
Enforces Subject-Independent partitioning, native rates, and distinct physiological task labels.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pickle
import numpy as np

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow
from .base_adapter import BaseDatasetAdapter
from .ecg_hr import detect_rpeaks_chunked, hr_reference_for_window

# Canonical WESAD physiological stress / affect labels
WESAD_AFFECT_LABELS = {
    0: "TRANSIENT",
    1: "BASELINE",
    2: "STRESS",
    3: "AMUSEMENT",
    4: "MEDITATION",
}


class WesadAdapter(BaseDatasetAdapter):
    """Adapter for the WESAD Wearable Stress and Affect Detection Dataset."""

    def __init__(self, raw_dir: Path, schema: SensorSchema):
        super().__init__("wesad", raw_dir, schema)
        self.dataset_root = self._locate_dataset_root()

    def _locate_dataset_root(self) -> Path:
        """Find the root directory containing S2, S3, etc."""
        candidates = [
            self.raw_dir / "WESAD",
            self.raw_dir,
        ]
        for c in candidates:
            if list(c.glob("S*/*.pkl")) or list(c.glob("S*/")):
                return c
        return self.raw_dir

    def list_participants(self) -> List[str]:
        """Return all available subject IDs (e.g., 'S2', 'S3', ...)."""
        pkl_files = sorted(list(self.dataset_root.glob("S*/*.pkl")))
        if pkl_files:
            return [p.parent.name for p in pkl_files]
        # Check subdirectories
        sub_dirs = [d.name for d in self.dataset_root.glob("S*") if d.is_dir()]
        return sorted(sub_dirs)

    def get_supported_modalities(self) -> List[str]:
        return ["ppg", "eda", "temperature", "accelerometer", "ecg"]

    def load_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
        use_wrist_only: bool = True,
    ) -> List[MultimodalWindow]:
        """
        Loads continuous multimodal physiological recordings for a subject from WESAD (.pkl).
        Extracts Empatica E4 wrist signals (BVP/PPG @ 64 Hz, EDA @ 4 Hz, TEMP @ 4 Hz, ACC @ 32 Hz)
        and aligns into 2-second windows with preserved native frequencies and physiological labels.
        """
        pkl_path = self.dataset_root / participant_id / f"{participant_id}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"WESAD subject pickle file not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            raw_dict = pickle.load(f, encoding="latin1")

        wrist_signals = raw_dict["signal"]["wrist"]
        labels_700hz = raw_dict["label"].flatten()

        # Wrist channels:
        # BVP: 64 Hz (counts / optical volume)
        # EDA: 4 Hz (uS)
        # TEMP: 4 Hz (°C)
        # ACC: 32 Hz (±2g in 1/64g units -> convert to g)
        bvp = wrist_signals["BVP"].flatten().astype(np.float32)
        eda = wrist_signals["EDA"].flatten().astype(np.float32)
        temp = wrist_signals["TEMP"].flatten().astype(np.float32)
        acc = (wrist_signals["ACC"] / 64.0).astype(np.float32) # Convert to g

        # Calculate time durations based on sampling frequencies
        num_bvp = len(bvp)
        dur_sec = num_bvp / 64.0 # 64 Hz base
        window_us = int(window_sec * 1e6)
        step_us = int((window_sec - overlap_sec) * 1e6)

        # Microsecond timebases for each native frequency
        ts_bvp = (np.arange(num_bvp) * (1e6 / 64.0)).astype(np.int64)
        ts_eda = (np.arange(len(eda)) * (1e6 / 4.0)).astype(np.int64)
        ts_temp = (np.arange(len(temp)) * (1e6 / 4.0)).astype(np.int64)
        ts_acc = (np.arange(len(acc)) * (1e6 / 32.0)).astype(np.int64)
        ts_lbl = (np.arange(len(labels_700hz)) * (1e6 / 700.0)).astype(np.int64)

        max_time_us = int(dur_sec * 1e6)
        windows: List[MultimodalWindow] = []
        curr_us = 0
        w_idx = 0

        while curr_us + window_us <= max_time_us:
            end_us = curr_us + window_us

            # Resolve label from 700 Hz stream
            l_s = np.searchsorted(ts_lbl, curr_us, side="left")
            l_e = np.searchsorted(ts_lbl, end_us, side="left")
            if l_e > l_s:
                w_labels = labels_700hz[l_s:l_e]
                # Filter valid affect states (1=baseline, 2=stress, 3=amusement, 4=meditation)
                valid_l = w_labels[(w_labels >= 1) & (w_labels <= 4)]
                if len(valid_l) > 0:
                    dom_lbl = int(np.bincount(valid_l).argmax())
                    lbl_name = WESAD_AFFECT_LABELS.get(dom_lbl, f"STATE_{dom_lbl}")

                    win_id = f"wesad_{participant_id}_w{w_idx:05d}"
                    mm_win = MultimodalWindow(
                        window_id=win_id,
                        start_time_us=curr_us,
                        end_time_us=end_us,
                        label=lbl_name,
                        metadata={
                            "dataset": "wesad",
                            "participant_id": participant_id,
                            "task_type": "physiological_affect",
                            "affect_id": dom_lbl,
                            "device": "Empatica_E4_wrist",
                        },
                    )

                    # 1. BVP / PPG Modality Window (64 Hz)
                    b_s = np.searchsorted(ts_bvp, curr_us, side="left")
                    b_e = np.searchsorted(ts_bvp, end_us, side="left")
                    if b_e > b_s:
                        bvp_slice = bvp[b_s:b_e].reshape(-1, 1)
                        bvp_mask = np.full(bvp_slice.shape, DataQuality.VALID, dtype=np.uint8)
                        # We map BVP into ppg_green1 channel for schema compatibility
                        w_ppg = ModalityWindow(
                            modality="ppg",
                            channel_names=["ppg_green1"],
                            timestamps_us=ts_bvp[b_s:b_e],
                            data=bvp_slice,
                            quality_mask=bvp_mask,
                        )
                        mm_win.add_modality(w_ppg)

                    # 2. EDA Modality Window (4 Hz)
                    e_s = np.searchsorted(ts_eda, curr_us, side="left")
                    e_e = np.searchsorted(ts_eda, end_us, side="left")
                    if e_e > e_s:
                        eda_slice = eda[e_s:e_e].reshape(-1, 1)
                        eda_mask = np.full(eda_slice.shape, DataQuality.VALID, dtype=np.uint8)
                        w_eda = ModalityWindow(
                            modality="eda",
                            channel_names=["eda"],
                            timestamps_us=ts_eda[e_s:e_e],
                            data=eda_slice,
                            quality_mask=eda_mask,
                        )
                        mm_win.add_modality(w_eda)

                    # 3. Temperature Modality Window (4 Hz)
                    t_s = np.searchsorted(ts_temp, curr_us, side="left")
                    t_e = np.searchsorted(ts_temp, end_us, side="left")
                    if t_e > t_s:
                        temp_slice = temp[t_s:t_e].reshape(-1, 1)
                        temp_mask = np.full(temp_slice.shape, DataQuality.VALID, dtype=np.uint8)
                        w_temp = ModalityWindow(
                            modality="temperature",
                            channel_names=["skin_temperature"],
                            timestamps_us=ts_temp[t_s:t_e],
                            data=temp_slice,
                            quality_mask=temp_mask,
                        )
                        mm_win.add_modality(w_temp)

                    # 4. Accelerometer Modality Window (32 Hz)
                    a_s = np.searchsorted(ts_acc, curr_us, side="left")
                    a_e = np.searchsorted(ts_acc, end_us, side="left")
                    if a_e > a_s:
                        acc_slice = acc[a_s:a_e]
                        acc_mask = np.full(acc_slice.shape, DataQuality.VALID, dtype=np.uint8)
                        w_acc = ModalityWindow(
                            modality="accelerometer",
                            channel_names=["accel_x", "accel_y", "accel_z"],
                            timestamps_us=ts_acc[a_s:a_e],
                            data=acc_slice,
                            quality_mask=acc_mask,
                        )
                        mm_win.add_modality(w_acc)

                    windows.append(mm_win)
                    w_idx += 1

            curr_us += step_us

        return windows

    def get_available_reference_targets(self) -> List[str]:
        """WESAD ECG can provide a derived HR target; affect labels remain separate."""
        return ["heart_rate_bpm_from_chest_ecg"]

    def get_supported_modalities(self) -> List[str]:
        """Wrist sensor streams emitted as model inputs by the default adapter."""
        return ["ppg", "eda", "temperature", "accelerometer"]

    @staticmethod
    def _slice_modality(
        modality: str,
        names: List[str],
        source: np.ndarray,
        sampling_rate_hz: float,
        start_seconds: float,
        end_seconds: float,
        scale: float = 1.0,
    ) -> Optional[ModalityWindow]:
        first = int(round(start_seconds * sampling_rate_hz))
        last = min(int(round(end_seconds * sampling_rate_hz)), len(source))
        if last <= first:
            return None
        data = np.asarray(source[first:last], dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if scale != 1.0:
            data = data * np.float32(scale)
        finite = np.isfinite(data)
        mask = np.where(finite, DataQuality.VALID, DataQuality.DROPPED).astype(np.uint8)
        indices = np.arange(first, last, dtype=np.int64)
        timestamps = np.rint(indices * (1_000_000.0 / sampling_rate_hz)).astype(np.int64)
        return ModalityWindow(modality, names, timestamps, data, mask)

    def iter_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
        use_wrist_only: bool = True,
        include_ecg_hr_target: bool = False,
        max_windows: Optional[int] = None,
    ):
        """Yield windows while retaining only one participant recording in memory.

        ``include_ecg_hr_target`` derives an auxiliary BPM target from chest ECG;
        ECG is not added to model inputs in wrist-only mode. Missing or implausible
        targets are ``None`` with a false target mask, never zero-filled.
        """
        pkl_path = self.dataset_root / participant_id / f"{participant_id}.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"WESAD subject pickle file not found: {pkl_path}")
        with pkl_path.open("rb") as stream:
            raw_dict = pickle.load(stream, encoding="latin1")

        wrist = raw_dict["signal"]["wrist"]
        labels_700hz = np.asarray(raw_dict["label"]).reshape(-1)
        bvp = np.asarray(wrist["BVP"])
        eda = np.asarray(wrist["EDA"])
        temp = np.asarray(wrist["TEMP"])
        acc = np.asarray(wrist["ACC"])
        ecg = None
        rpeaks = np.empty((0,), dtype=np.int64)
        if include_ecg_hr_target or not use_wrist_only:
            chest = raw_dict.get("signal", {}).get("chest", {})
            ecg = chest.get("ECG")
            if include_ecg_hr_target and ecg is not None:
                rpeaks = detect_rpeaks_chunked(np.asarray(ecg).reshape(-1), sampling_rate_hz=700.0)

        duration = min(len(bvp) / 64.0, len(labels_700hz) / 700.0)
        if window_sec <= 0 or not 0 <= overlap_sec < window_sec:
            raise ValueError("Require window_sec > 0 and 0 <= overlap_sec < window_sec")
        step_sec = window_sec - overlap_sec
        index = 0
        yielded = 0
        start_seconds = 0.0
        while start_seconds + window_sec <= duration:
            if max_windows is not None and yielded >= max_windows:
                break
            end_seconds = start_seconds + window_sec
            label_start = int(round(start_seconds * 700.0))
            label_end = min(int(round(end_seconds * 700.0)), len(labels_700hz))
            interval_labels = labels_700hz[label_start:label_end]
            valid_labels = interval_labels[(interval_labels >= 1) & (interval_labels <= 4)]
            affect_id = (
                int(np.bincount(valid_labels.astype(np.int64)).argmax())
                if len(valid_labels) else None
            )
            if affect_id is not None or include_ecg_hr_target:
                start_us = int(round(start_seconds * 1_000_000))
                end_us = int(round(end_seconds * 1_000_000))
                window = MultimodalWindow(
                    window_id=f"wesad_{participant_id}_w{index:05d}",
                    start_time_us=start_us,
                    end_time_us=end_us,
                    label=WESAD_AFFECT_LABELS[affect_id] if affect_id is not None else None,
                    metadata={
                        "dataset": "wesad",
                        "participant_id": participant_id,
                        "task_type": "physiological_affect" if affect_id is not None else "heart_rate_regression_reference",
                        "affect_id": affect_id,
                        "device": "Empatica_E4_wrist",
                        "source_sampling_hz": {"ppg": 64, "eda": 4, "temperature": 4,
                                               "accelerometer": 32, "ecg_reference": 700},
                        "source_units": {"ppg": "BVP counts", "eda": "uS",
                                         "temperature": "degC", "accelerometer": "1/64 g",
                                         "ecg_reference": "native RespiBAN ECG units"},
                        "reference_only_modalities": ["ecg_reference"],
                        "targets": {},
                    },
                )
                streams = (
                    ("ppg", ["ppg_green1"], bvp, 64.0, 1.0),
                    ("eda", ["eda"], eda, 4.0, 1.0),
                    ("temperature", ["skin_temperature"], temp, 4.0, 1.0),
                    ("accelerometer", ["accel_x", "accel_y", "accel_z"], acc, 32.0, 1.0 / 64.0),
                )
                for modality, names, source, rate, scale in streams:
                    modality_window = self._slice_modality(
                        modality, names, source, rate, start_seconds, end_seconds, scale
                    )
                    if modality_window is not None:
                        window.add_modality(modality_window)

                if include_ecg_hr_target:
                    if ecg is None:
                        reference = None
                    else:
                        reference = hr_reference_for_window(
                            rpeaks,
                            int(round(start_seconds * 700.0)),
                            int(round(end_seconds * 700.0)),
                            sampling_rate_hz=700.0,
                        )
                    target_available = reference is not None and reference.bpm is not None
                    window.metadata["targets"]["heart_rate_bpm"] = (
                        reference.bpm if target_available else None
                    )
                    window.metadata["targets"]["heart_rate_mask"] = bool(
                        target_available and reference.quality == DataQuality.VALID
                    )
                    window.metadata["targets"]["heart_rate_quality"] = (
                        reference.quality if reference is not None else int(DataQuality.UNAVAILABLE)
                    )
                    window.metadata["targets"]["rpeak_intervals"] = (
                        reference.accepted_intervals if reference is not None else 0
                    )
                    window.metadata["targets"]["rpeak_valid_fraction"] = (
                        reference.valid_interval_fraction if reference is not None else 0.0
                    )
                    window.metadata["targets"]["reference_method"] = (
                        "chunked 5-25 Hz Butterworth + R-peak detector; non-clinical target"
                    )

                if not use_wrist_only and ecg is not None:
                    ecg_window = self._slice_modality(
                        "ecg", ["ecg"], np.asarray(ecg).reshape(-1, 1), 700.0,
                        start_seconds, end_seconds,
                    )
                    if ecg_window is not None:
                        window.add_modality(ecg_window)
                yield window
                yielded += 1
            index += 1
            start_seconds += step_sec

    def load_participant_windows(
        self,
        participant_id: str,
        window_sec: float = 2.0,
        overlap_sec: float = 1.0,
        use_wrist_only: bool = True,
        include_ecg_hr_target: bool = False,
    ) -> List[MultimodalWindow]:
        """List-returning compatibility wrapper; use iter_participant_windows for streaming."""
        return list(self.iter_participant_windows(
            participant_id,
            window_sec=window_sec,
            overlap_sec=overlap_sec,
            use_wrist_only=use_wrist_only,
            include_ecg_hr_target=include_ecg_hr_target,
        ))
