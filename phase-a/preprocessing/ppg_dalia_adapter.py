"""Lazy participant-at-a-time adapter for PPG-DaLiA stored in its source ZIP."""

from __future__ import annotations

import gc
import math
import pickle
import re
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np

from src.sensor_record import ModalityWindow, MultimodalWindow
from src.sensor_schema import DataQuality, SensorSchema
from .base_adapter import BaseDatasetAdapter


PARTICIPANT_RE = re.compile(r"^PPG_FieldStudy/(S\d+)/\1\.pkl$")
WINDOW_SECONDS = 8
STEP_SECONDS = 2


class PpgDaliaAdapter(BaseDatasetAdapter):
    """Reads one compressed participant pickle and yields labeled windows.

    The 22.48 GiB expanded tree is not extracted. Only one participant pickle
    is materialized at once (about 1.2--1.7 GiB expanded for this release), and
    each emitted window contains only its own small signal slices.
    """

    def __init__(self, archive_path: Path, schema: SensorSchema, internal_root: str = "PPG_FieldStudy"):
        self.archive_path = Path(archive_path)
        if not self.archive_path.is_file():
            raise FileNotFoundError(f"PPG-DaLiA archive not found: {self.archive_path}")
        super().__init__("ppg_dalia", self.archive_path.parent, schema)
        self.internal_root = internal_root.strip("/")
        self.audit_counts = {"participants_loaded": 0, "missing_modalities": {}, "invalid_hr_targets": 0}

    def list_participants(self) -> list[str]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            participants = set()
            prefix = self.internal_root + "/"
            for info in archive.infolist():
                if not info.filename.startswith(prefix):
                    continue
                match = PARTICIPANT_RE.fullmatch(info.filename)
                if match:
                    participants.add(match.group(1))
            return sorted(participants, key=lambda name: int(name[1:]))

    def get_supported_modalities(self) -> list[str]:
        return ["ppg", "accelerometer", "eda", "temperature", "ecg"]

    @staticmethod
    def _matrix(values: np.ndarray) -> np.ndarray:
        array = np.asarray(values)
        if array.ndim == 1:
            return array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError(f"Expected 1D or 2D sensor signal, received {array.shape}")
        return array

    @staticmethod
    def _window_modality(
        modality: str,
        channel_names: list[str],
        source: np.ndarray,
        start_index: int,
        end_index: int,
        sample_rate_hz: float,
        scale: float = 1.0,
    ) -> ModalityWindow | None:
        if source is None or end_index <= start_index or start_index >= len(source):
            return None
        end_index = min(end_index, len(source))
        values = np.asarray(source[start_index:end_index], dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if scale != 1.0:
            values = values * np.float32(scale)
        finite = np.isfinite(values)
        quality = np.where(finite, DataQuality.VALID, DataQuality.DROPPED).astype(np.uint8)
        sample_indices = np.arange(start_index, end_index, dtype=np.int64)
        timestamps_us = np.rint(sample_indices * (1_000_000.0 / sample_rate_hz)).astype(np.int64)
        return ModalityWindow(modality, channel_names, timestamps_us, values, quality)

    @staticmethod
    def _extract_array(group: dict, name: str) -> np.ndarray | None:
        value = group.get(name)
        if value is None:
            return None
        return PpgDaliaAdapter._matrix(np.asarray(value))

    def iter_participant_windows(
        self,
        participant_id: str,
        max_windows: int | None = None,
        include_reference_ecg: bool = True,
    ) -> Iterator[MultimodalWindow]:
        if participant_id not in self.list_participants():
            raise FileNotFoundError(f"PPG-DaLiA participant not present: {participant_id}")
        member = f"{self.internal_root}/{participant_id}/{participant_id}.pkl"
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            with archive.open(member, "r") as stream:
                record = pickle.load(stream, encoding="latin1")

        if "signal" not in record or "wrist" not in record["signal"]:
            raise ValueError(f"Missing synchronized signal structure in {member}")
        wrist = record["signal"]["wrist"]
        chest = record["signal"].get("chest", {})
        bvp = self._extract_array(wrist, "BVP")
        acc = self._extract_array(wrist, "ACC")
        eda = self._extract_array(wrist, "EDA")
        temp = self._extract_array(wrist, "TEMP")
        ecg = self._extract_array(chest, "ECG")
        labels = np.asarray(record.get("label", ()), dtype=np.float32).reshape(-1)
        if bvp is None or acc is None or len(labels) == 0:
            raise ValueError(f"Missing required BVP, accelerometer, or ECG-derived HR labels in {member}")
        self.audit_counts["participants_loaded"] += 1

        rates = {"ppg": 64.0, "accelerometer": 32.0, "eda": 4.0, "temperature": 4.0, "ecg": 700.0}
        source_lengths = {"ppg": len(bvp), "accelerometer": len(acc),
                         "eda": None if eda is None else len(eda),
                         "temperature": None if temp is None else len(temp),
                         "ecg": None if ecg is None else len(ecg)}
        step_samples = int(STEP_SECONDS * rates["ppg"])
        window_samples = int(WINDOW_SECONDS * rates["ppg"])

        for index, target in enumerate(labels):
            if max_windows is not None and index >= max_windows:
                break
            start_seconds = index * STEP_SECONDS
            end_seconds = start_seconds + WINDOW_SECONDS
            start_time_us = start_seconds * 1_000_000
            end_time_us = end_seconds * 1_000_000
            start_ppg = index * step_samples
            end_ppg = start_ppg + window_samples
            valid_hr = bool(np.isfinite(target) and 25.0 <= float(target) <= 240.0)
            if not valid_hr:
                self.audit_counts["invalid_hr_targets"] += 1

            window = MultimodalWindow(
                window_id=f"ppg_dalia_{participant_id}_w{index:05d}",
                start_time_us=start_time_us,
                end_time_us=end_time_us,
                label=None,
                metadata={
                    "dataset": "ppg_dalia",
                    "participant_id": participant_id,
                    "window_index": index,
                    "target": {"heart_rate_bpm": float(target) if np.isfinite(target) else None,
                               "heart_rate_mask": valid_hr,
                               "heart_rate_reference": "official ECG-derived mean instantaneous HR"},
                    "reference_only_modalities": ["ecg"],
                    "source_sampling_hz": rates,
                    "source_units": {
                        "ppg": "raw BVP counts",
                        "accelerometer": "1/64 g (converted to g in the emitted window)",
                        "eda": "uS",
                        "temperature": "degC",
                        "ecg": "native RespiBAN units; no scale conversion",
                    },
                    "source_sample_lengths": source_lengths,
                    "source_label_count": int(len(labels)),
                    "source_window": {"start_seconds": start_seconds,
                                       "duration_seconds": WINDOW_SECONDS,
                                       "step_seconds": STEP_SECONDS,
                                       "hr_label_index": index},
                },
            )

            specs = (
                ("ppg", ["ppg_green1"], bvp, 64.0, 1.0),
                ("accelerometer", ["accel_x", "accel_y", "accel_z"], acc, 32.0, 1.0 / 64.0),
                ("eda", ["eda"], eda, 4.0, 1.0),
                ("temperature", ["skin_temperature"], temp, 4.0, 1.0),
                ("ecg", ["ecg"], ecg, 700.0, 1.0),
            )
            for modality, names, source, rate, scale in specs:
                # Chest ECG is retained as a reference by default. Teacher/student
                # wrist-only extraction can omit its large 700 Hz per-window copy.
                if modality == "ecg" and not include_reference_ecg:
                    continue
                if source is None:
                    self.audit_counts["missing_modalities"][modality] = (
                        self.audit_counts["missing_modalities"].get(modality, 0) + 1
                    )
                    continue
                first = int(round(start_seconds * rate))
                last = int(round(end_seconds * rate))
                stream_window = self._window_modality(
                    modality, names, source, first, last, rate, scale=scale
                )
                if stream_window is not None:
                    window.add_modality(stream_window)
            yield window

        del record, wrist, chest, bvp, acc, eda, temp, ecg, labels
        gc.collect()

    def load_participant_windows(self, participant_id: str, **kwargs) -> list[MultimodalWindow]:
        """Compatibility convenience; prefer iter_participant_windows for bounded output memory."""
        return list(self.iter_participant_windows(participant_id, **kwargs))
