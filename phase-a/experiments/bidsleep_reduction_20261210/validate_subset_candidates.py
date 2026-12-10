"""Stream the proposed ten participants through the production BIDSleep adapter."""
from __future__ import annotations

import json
import os
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

RUN = Path(__file__).resolve().parent
PHASE_A = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PHASE_A))
from preprocessing.bidsleep_adapter import BIDSLEEP_LABELS, BIDSleepAdapter  # noqa: E402
from src.sensor_schema import DataQuality, SensorSchema  # noqa: E402

ROOT = Path(os.environ.get("BIDSLEEP_ROOT", r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participants", nargs="*", help="optionally validate only named participants")
    args = parser.parse_args()
    started = time.perf_counter()
    audit = json.loads((RUN / "storage_audit.json").read_text(encoding="utf-8"))
    chosen = audit["proposed_subset_participants"]
    if args.participants:
        requested = set(args.participants)
        all_participants = audit["participant_storage_and_label_coverage"]
        unknown = requested - set(all_participants)
        if unknown:
            raise ValueError(f"Unknown participants: {sorted(unknown)}")
        chosen = {split: [pid for pid in sorted(requested) if all_participants[pid]["split"] == split]
                  for split in ("train", "validation", "test")}
        chosen = {split: ids for split, ids in chosen.items() if ids}
    schema = SensorSchema.load_from_yaml(PHASE_A / "config" / "sensor_schema.yaml")
    adapter = BIDSleepAdapter(ROOT, schema, label_source="expert_label", timezone="America/New_York")
    results = {"dataset_root": str(ROOT), "participants": {}, "selected": chosen, "errors": [], "all_supported_stages_per_split": {}}
    for split, ids in chosen.items():
        split_counts = Counter()
        for pid in ids:
            counts = Counter()
            quality = Counter()
            rates_accel, rates_hr = [], []
            windows = nights = 0
            missing_accel_windows = missing_hr_windows = 0
            for night in adapter.list_nights(pid):
                nights += 1
                for w in adapter.iter_night_windows(pid, night):
                    windows += 1
                    if w.metadata.get("sleep_stage_mask"):
                        counts[w.label] += 1
                        split_counts[w.label] += 1
                    if not w.has_modality("accelerometer"):
                        missing_accel_windows += 1
                    else:
                        m = w.get_modality("accelerometer")
                        quality["accel_samples"] += len(m.timestamps_us)
                        quality["accel_valid"] += int(np.count_nonzero(m.quality_mask == DataQuality.VALID))
                        quality["accel_dropped"] += int(np.count_nonzero(m.quality_mask == DataQuality.DROPPED))
                        quality["accel_nonfinite"] += int(np.count_nonzero(~np.isfinite(m.data)))
                        quality["accel_nonmonotonic_intervals"] += int(np.count_nonzero(np.diff(m.timestamps_us) <= 0))
                        if m.effective_sampling_rate > 0:
                            rates_accel.append(m.effective_sampling_rate)
                    hr = w.metadata["auxiliary_streams"]["heart_rate"]
                    ht = hr["timestamps_us"]; hv = hr["data"]; hm = hr["quality_mask"]
                    if not len(ht):
                        missing_hr_windows += 1
                    else:
                        quality["hr_samples"] += len(ht)
                        quality["hr_valid"] += int(np.count_nonzero(hm == DataQuality.VALID))
                        quality["hr_dropped"] += int(np.count_nonzero(hm == DataQuality.DROPPED))
                        quality["hr_nonfinite"] += int(np.count_nonzero(~np.isfinite(hv)))
                        quality["hr_nonmonotonic_intervals"] += int(np.count_nonzero(np.diff(ht) <= 0))
                        if len(ht) > 1 and ht[-1] > ht[0]:
                            rates_hr.append((len(ht)-1) / ((ht[-1]-ht[0]) / 1e6))
                    if (w.end_time_us - w.start_time_us) != 30_000_000:
                        results["errors"].append(f"{pid}/{night}/{w.window_id}: epoch duration mismatch")
            if windows == 0:
                results["errors"].append(f"{pid}: no epochs emitted")
            for stage in ["WAKE", "N1", "N2", "N3", "REM"]:
                if counts[stage] == 0:
                    results["errors"].append(f"{pid}: no labeled support for {stage}")
            results["participants"][pid] = {
                "split": split, "nights": nights, "epochs": windows,
                "labeled_stage_counts": {k: int(counts[k]) for k in ["WAKE", "N1", "N2", "N3", "REM"]},
                "missing_accelerometer_epochs": missing_accel_windows,
                "missing_hr_epochs": missing_hr_windows,
                "quality": dict(quality),
                "accelerometer_median_effective_hz": float(np.median(rates_accel)) if rates_accel else None,
                "heart_rate_median_effective_hz": float(np.median(rates_hr)) if rates_hr else None,
            }
        results["all_supported_stages_per_split"][split] = {s: int(split_counts[s]) for s in ["WAKE", "N1", "N2", "N3", "REM"]}
    results["elapsed_seconds"] = time.perf_counter() - started
    results["process_peak_working_set_bytes"] = psutil.Process().memory_info().peak_wset
    results["adapter_audit_counts"] = adapter.audit_counts
    results["status"] = "passed" if not results["errors"] else "failed"
    out_path = Path(os.environ.get("BIDSLEEP_VALIDATION_OUTPUT", RUN / "subset_candidate_validation.json"))
    if out_path.exists() and os.environ.get("BIDSLEEP_ALLOW_VALIDATION_REPLACE") != "1":
        raise FileExistsError(f"Refusing to overwrite validation results: {out_path}")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"status": results["status"], "participants": len(results["participants"]),
                      "windows": sum(p["epochs"] for p in results["participants"].values()),
                      "per_split_label_counts": results["all_supported_stages_per_split"],
                      "elapsed_seconds": results["elapsed_seconds"],
                      "peak_working_set_bytes": results["process_peak_working_set_bytes"],
                      "errors": results["errors"][:20]}, indent=2))


if __name__ == "__main__":
    main()
