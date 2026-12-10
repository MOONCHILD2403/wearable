"""
Multi-Rate Sensor Alignment Engine (Phase A).
Aligns asynchronous and heterogeneous multi-rate sensor modalities into
synchronized MultimodalWindow containers without fabricating data or forcing uniform resampling.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from src.sensor_record import ModalityWindow, MultimodalWindow
from .windowing import slice_into_modality_windows


def align_multi_rate_streams(
    streams: Dict[str, Dict[str, Any]],
    window_sec: float = 2.0,
    overlap_sec: float = 1.0,
    dataset_name: str = "",
    participant_id: str = "",
    label_stream: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> List[MultimodalWindow]:
    """
    Aligns multiple asynchronous sensor streams into synchronized MultimodalWindow objects.

    Args:
        streams: Mapping from modality name to dict containing:
                 'channel_names': List[str],
                 'timestamps_us': np.ndarray,
                 'data': np.ndarray,
                 'quality_mask': np.ndarray
        window_sec: Nominal window length in seconds (e.g. 2.0s)
        overlap_sec: Nominal overlap length in seconds (e.g. 1.0s)
        dataset_name: Identifier of originating dataset (e.g. 'pamap2', 'wesad')
        participant_id: Identifier of subject (e.g. 'subject101', 'S2')
        label_stream: Optional (timestamps_us, labels) for temporal ground truth alignment
    Returns:
        List of aligned MultimodalWindow containers
    """
    if not streams:
        return []

    window_us = int(window_sec * 1e6)
    step_us = int((window_sec - overlap_sec) * 1e6)

    # 1. Determine common global time range across primary continuous streams
    starts = [s["timestamps_us"][0] for s in streams.values() if len(s["timestamps_us"]) > 0]
    ends = [s["timestamps_us"][-1] for s in streams.values() if len(s["timestamps_us"]) > 0]

    if not starts or not ends:
        return []

    global_start_us = max(starts)
    global_end_us = min(ends)

    if global_end_us - global_start_us < window_us:
        return []

    # 2. Slice each modality into intervals matching [curr_ts, curr_ts + window_us)
    multimodal_windows: List[MultimodalWindow] = []
    curr_ts = global_start_us
    window_idx = 0

    while curr_ts + window_us <= global_end_us:
        w_end_ts = curr_ts + window_us
        win_id = f"{dataset_name}_{participant_id}_w{window_idx:05d}"

        # Resolve ground truth label for this window if provided
        window_label: Optional[str] = None
        if label_stream is not None:
            lbl_ts, lbl_vals = label_stream
            idx = np.searchsorted(lbl_ts, curr_ts, side="left")
            if idx < len(lbl_vals):
                window_label = str(lbl_vals[idx])

        mm_win = MultimodalWindow(
            window_id=win_id,
            start_time_us=curr_ts,
            end_time_us=w_end_ts,
            label=window_label,
            metadata={
                "dataset": dataset_name,
                "participant_id": participant_id,
                "window_index": window_idx,
            },
        )

        # Slice each modality over [curr_ts, w_end_ts)
        has_data = False
        for mod_name, mod_data in streams.items():
            ts = mod_data["timestamps_us"]
            data = mod_data["data"]
            mask = mod_data["quality_mask"]
            ch_names = mod_data["channel_names"]

            s_idx = np.searchsorted(ts, curr_ts, side="left")
            e_idx = np.searchsorted(ts, w_end_ts, side="left")

            if e_idx > s_idx:
                has_data = True
                w_mod = ModalityWindow(
                    modality=mod_name,
                    channel_names=ch_names,
                    timestamps_us=ts[s_idx:e_idx].copy(),
                    data=data[s_idx:e_idx].copy(),
                    quality_mask=mask[s_idx:e_idx].copy(),
                )
                mm_win.add_modality(w_mod)

        if has_data:
            multimodal_windows.append(mm_win)
            window_idx += 1

        curr_ts += step_us

    return multimodal_windows
