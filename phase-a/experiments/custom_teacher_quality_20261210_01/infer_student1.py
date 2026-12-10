"""Run the validation-selected FP32 Student 1 on preprocessed windows.

Input NPZ keys: signal and valid, each [N, 10, 256]. The signal must already
use the same preprocessing/normalization as the project's cached windows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from custom_models import SharedStudent1

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
NAMES = {
    "activity_uci": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"],
    "activity_pamap": ["LYING", "SITTING", "STANDING", "WALKING", "RUNNING", "CYCLING", "NORDIC_WALKING", "WATCHING_TV", "COMPUTER_WORK", "CAR_DRIVING", "ASCENDING_STAIRS", "DESCENDING_STAIRS", "VACUUM_CLEANING", "IRONING", "FOLDING_LAUNDRY", "HOUSE_CLEANING", "PLAYING_SOCCER", "ROPE_JUMPING"],
    "sleep": ["WAKE", "N1", "N2", "N3", "REM"],
    "wesad": ["BASELINE", "STRESS", "AMUSEMENT", "MEDITATION"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_npz", type=Path)
    ap.add_argument("output_json", type=Path)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with np.load(args.input_npz, allow_pickle=False) as z:
        signal = np.asarray(z["signal"], dtype=np.float32)
        valid = np.asarray(z["valid"], dtype=bool)
        sample_ids = z["sample_id"].astype(str).tolist() if "sample_id" in z else [str(i) for i in range(len(signal))]
    if signal.ndim != 3 or signal.shape[1:] != (10, 256) or valid.shape != signal.shape:
        raise ValueError(f"expected signal/valid [N,10,256], got {signal.shape}/{valid.shape}")
    if len(sample_ids) != len(signal) or not np.isfinite(signal).all():
        raise ValueError("invalid sample IDs or nonfinite input signal")
    selection = json.loads((RUN / "student_selection.json").read_text(encoding="utf-8"))
    ck = torch.load(RUN / "student1_selected_fp32.pt", map_location="cpu", weights_only=False)
    audit = json.loads((RUN / "cache_audit.json").read_text(encoding="utf-8"))
    hr = audit["datasets"]["ppg_dalia"]["train"]
    model = SharedStudent1(float(hr["hr_train_mean_bpm"]), float(hr["hr_train_std_bpm"]))
    model.load_state_dict(ck["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    with torch.inference_mode():
        out = model(torch.from_numpy(signal).to(device), torch.from_numpy(valid.astype(np.float32)).to(device))
    result = {"selected_variant": selection["selected_variant"], "selected_epoch": selection["selected_epoch"], "input_preprocessed": True, "sample_ids": sample_ids, "predictions": []}
    for i in range(len(signal)):
        row = {"sample_id": sample_ids[i]}
        for task, names in NAMES.items():
            key = "activity_uci" if task == "activity_uci" else "activity_pamap" if task == "activity_pamap" else task
            pred = int(out[key][i].argmax().item())
            row[task] = {"class_id": pred, "class_name": names[pred]}
        row["heart_rate_bpm"] = float(out["hr_bpm"][i].item())
        row["quality_fraction_per_channel"] = torch.sigmoid(out["quality"][i]).cpu().tolist()
        result["predictions"].append(row)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"predictions": len(result["predictions"]), "selected_variant": result["selected_variant"], "output": str(args.output_json)}))


if __name__ == "__main__":
    main()
