"""Lazy, night-at-a-time adapter for the BIDSleep Apple Watch dataset."""

from __future__ import annotations

import csv
from itertools import chain
import math
from datetime import datetime
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo

import numpy as np
from scipy.io import loadmat

from src.sensor_record import ModalityWindow, MultimodalWindow
from src.sensor_schema import DataQuality, SensorSchema
from .base_adapter import BaseDatasetAdapter


BIDSLEEP_LABELS = {0: "WAKE", 1: "N1", 2: "N2", 3: "N3", 4: "REM", 5: "UNKNOWN"}


class BIDSleepAdapter(BaseDatasetAdapter):
    """Reads one subject-night and one 30-second epoch at a time.

    CSV streams are never read into a whole-night or whole-dataset dataframe.
    Missing or unknown labels are represented by ``label=None`` and a false
    sleep-stage target mask; sensor values are not substituted with zeros.
    """

    def __init__(
        self,
        raw_dir: Path,
        schema: SensorSchema,
        label_source: str = "expert_label",
        timezone: str = "America/New_York",
        epoch_seconds: int = 30,
    ):
        self.dataset_root = Path(raw_dir)
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"BIDSleep root not found: {self.dataset_root}")
        super().__init__("bidsleep", self.dataset_root, schema)
        if label_source not in {"expert_label", "dreem_label"}:
            raise ValueError("label_source must be expert_label or dreem_label")
        self.label_source = label_source
        self.timezone = ZoneInfo(timezone)
        self.epoch_seconds = int(epoch_seconds)
        self.audit_counts = {"nights_seen": 0, "nights_without_label_file": 0, "malformed_csv_rows": 0}

    def _participant_dirs(self) -> list[Path]:
        return sorted(
            p for p in self.dataset_root.iterdir()
            if p.is_dir() and p.name.startswith("Bidslab")
        )

    def list_participants(self) -> list[str]:
        return [p.name for p in self._participant_dirs()]

    def list_nights(self, participant_id: str) -> list[str]:
        participant = self.dataset_root / participant_id
        if not participant.is_dir() or not participant_id.startswith("Bidslab"):
            raise FileNotFoundError(f"BIDSleep participant not found: {participant_id}")
        return sorted(
            (p.name for p in participant.iterdir() if p.is_dir() and p.name.isdigit()),
            key=int,
        )

    def get_supported_modalities(self) -> list[str]:
        return ["accelerometer", "heart_rate"]

    def _load_labels(self, path: Path) -> tuple[np.ndarray | None, np.ndarray | None, int | None]:
        if not path.is_file():
            return None, None, None
        contents = loadmat(path, squeeze_me=True, struct_as_record=False)
        expert = contents.get("expert_label")
        dreem = contents.get("dreem_label")
        chosen = expert if self.label_source == "expert_label" else dreem
        if chosen is None:
            return None, None, None
        chosen = np.asarray(chosen).reshape(-1)
        expert = None if expert is None else np.asarray(expert).reshape(-1)
        dreem = None if dreem is None else np.asarray(dreem).reshape(-1)
        raw_start = contents.get("recStart")
        if raw_start is None:
            raise ValueError(f"Missing recStart in BIDSleep labels file: {path}")
        if isinstance(raw_start, np.ndarray):
            raw_start = raw_start.item()
        start = datetime.strptime(str(raw_start), "%Y-%m-%d %H:%M:%S").replace(tzinfo=self.timezone)
        start_us = int(round(start.timestamp() * 1_000_000))
        return chosen, (expert, dreem), start_us

    def _csv_epoch_stream(
        self,
        path: Path,
        start_us: int,
        epoch_count: int,
        channels: int,
        has_header: bool,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield per-epoch timestamps, values, and masks using bounded memory."""
        if not path.is_file():
            for _ in range(epoch_count):
                yield (np.empty((0,), np.int64), np.empty((0, channels), np.float32),
                       np.empty((0, channels), np.uint8))
            return

        ts_rows: list[int] = []
        value_rows: list[list[float]] = []
        mask_rows: list[list[int]] = []
        current_epoch = 0

        def flush() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.asarray(ts_rows, dtype=np.int64),
                np.asarray(value_rows, dtype=np.float32).reshape(-1, channels),
                np.asarray(mask_rows, dtype=np.uint8).reshape(-1, channels),
            )

        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            first = next(rows, None)
            if first is None:
                for _ in range(epoch_count):
                    yield (np.empty((0,), np.int64), np.empty((0, channels), np.float32),
                           np.empty((0, channels), np.uint8))
                return
            if not (has_header and first and first[0].strip().lower() == "timestamp"):
                rows = chain((first,), rows)

            previous_timestamp: int | None = None
            for row in rows:
                if not row:
                    continue
                try:
                    timestamp_s = float(row[0])
                    if not math.isfinite(timestamp_s):
                        raise ValueError("non-finite timestamp")
                except (TypeError, ValueError):
                    self.audit_counts["malformed_csv_rows"] += 1
                    continue

                timestamp_us = int(round(timestamp_s * 1_000_000))
                epoch = (timestamp_us - start_us) // (self.epoch_seconds * 1_000_000)
                if epoch < 0:
                    continue
                if epoch >= epoch_count:
                    break
                while current_epoch < epoch:
                    yield flush()
                    ts_rows.clear()
                    value_rows.clear()
                    mask_rows.clear()
                    current_epoch += 1

                values: list[float] = []
                masks: list[int] = []
                for index in range(channels):
                    try:
                        value = float(row[index + 1])
                        valid = math.isfinite(value)
                    except (IndexError, TypeError, ValueError):
                        value, valid = float("nan"), False
                    values.append(value)
                    masks.append(int(DataQuality.VALID if valid else DataQuality.DROPPED))
                if previous_timestamp is not None and timestamp_us <= previous_timestamp:
                    masks = [int(DataQuality.DROPPED)] * channels
                previous_timestamp = timestamp_us
                ts_rows.append(timestamp_us)
                value_rows.append(values)
                mask_rows.append(masks)

            while current_epoch < epoch_count:
                yield flush()
                ts_rows.clear()
                value_rows.clear()
                mask_rows.clear()
                current_epoch += 1

    def iter_night_windows(self, participant_id: str, night_id: str) -> Iterator[MultimodalWindow]:
        night = self.dataset_root / participant_id / str(night_id)
        if not night.is_dir():
            raise FileNotFoundError(f"BIDSleep night not found: {participant_id}/{night_id}")
        self.audit_counts["nights_seen"] += 1
        labels_path = night / "labels.mat"
        labels, both_labels, start_us = self._load_labels(labels_path)
        if labels is None or start_us is None:
            # Without a valid epoch origin and labels there is no defensible
            # supervised alignment; skip the night and report it explicitly.
            self.audit_counts["nights_without_label_file"] += 1
            return

        count = len(labels)
        motion_epochs = self._csv_epoch_stream(
            night / "motion.csv", start_us, count, channels=3, has_header=True
        )
        hr_epochs = self._csv_epoch_stream(
            night / "hr.csv", start_us, count, channels=1, has_header=False
        )
        expert, dreem = both_labels

        for index, (motion, hr) in enumerate(zip(motion_epochs, hr_epochs)):
            code = int(labels[index])
            name = BIDSLEEP_LABELS.get(code)
            valid_target = name is not None and code != 5
            start_epoch_us = start_us + index * self.epoch_seconds * 1_000_000
            window = MultimodalWindow(
                window_id=f"bidsleep_{participant_id}_n{night_id}_e{index:04d}",
                start_time_us=start_epoch_us,
                end_time_us=start_epoch_us + self.epoch_seconds * 1_000_000,
                label=name,
                metadata={
                    "dataset": "bidsleep",
                    "participant_id": participant_id,
                    "night_id": str(night_id),
                    "epoch_index": index,
                    "label_source": self.label_source,
                    "sleep_stage_code": code,
                    "sleep_stage_mask": bool(valid_target),
                    "expert_label_code": None if expert is None or index >= len(expert) else int(expert[index]),
                    "dreem_label_code": None if dreem is None or index >= len(dreem) else int(dreem[index]),
                    "timestamp_reference": "Unix microseconds; recStart interpreted in configured timezone",
                    "source_units": {"accelerometer": "g", "heart_rate": "bpm"},
                    "source_sampling_hz": {"accelerometer": "irregular Apple Watch stream (~50 Hz)",
                                            "heart_rate": "irregular Apple Watch IHR stream (~0.2 Hz)"},
                },
            )
            for modality, stream, names in (
                ("accelerometer", motion, ["accel_x", "accel_y", "accel_z"]),
            ):
                timestamps, values, mask = stream
                if len(timestamps):
                    window.add_modality(ModalityWindow(modality, names, timestamps, values, mask))
            hr_timestamps, hr_values, hr_mask = hr
            window.metadata["auxiliary_streams"] = {
                "heart_rate": {
                    "timestamps_us": hr_timestamps,
                    "data": hr_values,
                    "quality_mask": hr_mask,
                    "channel_names": ["heart_rate_bpm"],
                    "sampling_rate_hz": "approximately 0.2; irregular source timestamps",
                    "unit": "bpm",
                }
            }
            yield window

    def iter_participant_windows(self, participant_id: str) -> Iterator[MultimodalWindow]:
        for night_id in self.list_nights(participant_id):
            yield from self.iter_night_windows(participant_id, night_id)

    def load_participant_windows(self, participant_id: str, **kwargs) -> list[MultimodalWindow]:
        """Compatibility convenience; prefer the generator to bound memory."""
        return list(self.iter_participant_windows(participant_id))
