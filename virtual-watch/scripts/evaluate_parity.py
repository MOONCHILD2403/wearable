"""Compare Renode firmware vectors with outputs from the same Python TFLite runs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WATCH = ROOT / "virtual-watch"
DATA = WATCH / "testdata"
LOG = WATCH / "firmware" / "build" / "renode_uart.log"
MEMORY_REPORT = WATCH / "firmware" / "build" / "memory_report.json"
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
RESULT_RE = re.compile(r"VECTOR_RESULT index=(\d+) test_index=(\d+) true_class=(\d+) output=(-?\d+(?:,-?\d+){5}) predicted=(\d+) timer_ticks=(\d+) latency_us=(\d+)")


def main() -> None:
    with np.load(DATA / "uci_har_test_int8.npz") as vectors:
        expected = vectors["python_outputs"]
        labels = vectors["labels"]
        subjects = vectors["subjects"]
        selected = vectors["selected_indices"]
    text = LOG.read_text(encoding="utf-8", errors="replace")
    robot_output = LOG.parent / "renode-results" / "robot_output.xml"
    if robot_output.exists():
        text += "\n" + robot_output.read_text(encoding="utf-8", errors="replace")
    firmware = {}
    for match in RESULT_RE.finditer(text):
        vector_idx, test_idx, true_class, raw_output, predicted, timer_ticks, latency_us = match.groups()
        firmware[int(vector_idx)] = {
            "test_index": int(test_idx), "true_class": int(true_class),
            "output": [int(x) for x in raw_output.split(",")],
            "predicted": int(predicted), "timer_ticks": int(timer_ticks), "latency_us": int(latency_us),
        }
    if sorted(firmware) != list(range(len(selected))):
        raise SystemExit(f"Expected {len(selected)} firmware vector results, got {sorted(firmware)}")
    rows = []
    for slot, test_idx in enumerate(selected):
        result = firmware[slot]
        py_output = expected[int(test_idx)].astype(int).tolist()
        if result["test_index"] != int(test_idx) or result["true_class"] != int(labels[test_idx]):
            raise SystemExit(f"Firmware vector mapping mismatch at slot {slot}")
        rows.append({
            "firmware_slot": slot,
            "test_window_index": int(test_idx),
            "subject": str(subjects[test_idx]),
            "true_class_id": int(labels[test_idx]),
            "true_class": CLASSES[int(labels[test_idx])],
            "python_output_int8": py_output,
            "firmware_output_int8": result["output"],
            "output_exact_match": py_output == result["output"],
            "python_predicted_class_id": int(np.argmax(py_output)),
            "firmware_predicted_class_id": result["predicted"],
            "predicted_class_match": int(np.argmax(py_output)) == result["predicted"],
            "zephyr_timer_ticks": result["timer_ticks"],
            "renode_timer_latency_us": result["latency_us"],
        })
    exact = sum(row["output_exact_match"] for row in rows)
    predictions = sum(row["predicted_class_match"] for row in rows)
    parity = {
        "source": "held-out UCI HAR test participants only",
        "test_window_count": int(len(labels)),
        "firmware_window_count": len(rows),
        "all_six_classes_represented": len({r["true_class_id"] for r in rows}) == 6,
        "exact_output_agreement": {"count": exact, "total": len(rows), "fraction": exact / len(rows)},
        "predicted_class_agreement": {"count": predictions, "total": len(rows), "fraction": predictions / len(rows)},
        "firmware_vectors": rows,
    }
    (DATA / "parity_report.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    timer_ticks = [r["timer_ticks"] for r in firmware.values() if r["timer_ticks"] > 0]
    profile = {
        "timing_source": "Zephyr k_cycle_get_32 backed by the nRF RTC system timer in Renode",
        "timing_classification": "Renode simulated timer measurement; 32.768 kHz tick resolution, not physical nRF52840 timing",
        "timer_frequency_hz": 32768,
        "scope": "TFLM Invoke only; input copy and UART excluded",
        "cpu_cycle_count": None,
        "cpu_cycle_count_status": "Cortex-M DWT CYCCNT is not implemented by the current Renode nRF52840 platform.",
        "system_timer_ticks": ({"minimum": min(timer_ticks), "median": float(np.median(timer_ticks)), "maximum": max(timer_ticks), "per_vector": timer_ticks} if timer_ticks else None),
        "renode_simulated_latency_us": ({"minimum": min(r["renode_timer_latency_us"] for r in rows), "median": float(np.median([r["renode_timer_latency_us"] for r in rows])), "maximum": max(r["renode_timer_latency_us"] for r in rows)} if rows else None),
        "energy": {"value": None, "status": "not estimated; no calibrated target power model"},
        "stack": {"source": "Zephyr main-thread stack sentinel high-water estimate sampled after each Invoke", "sampled_peak_used_bytes": None},
    }
    stack_match = re.search(r"MAIN_STACK size=(\d+) minimum_unused=(\d+) estimated_peak_used=(\d+)", text)
    if stack_match:
        size, unused, used = map(int, stack_match.groups())
        profile["stack"].update({"configured_bytes": size, "minimum_unused_bytes": unused, "sampled_peak_used_bytes": used})
    (DATA / "inference_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    mem = json.loads(MEMORY_REPORT.read_text(encoding="utf-8"))
    mem["inference_profile"] = profile
    mem["parity"] = {"firmware_windows": len(rows), "exact_output_matches": exact, "predicted_class_matches": predictions}
    MEMORY_REPORT.write_text(json.dumps(mem, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"exact_output_matches": f"{exact}/{len(rows)}", "class_matches": f"{predictions}/{len(rows)}", "system_timer_ticks": profile["system_timer_ticks"], "stack": profile["stack"]}, indent=2))
    if exact != len(rows) or predictions != len(rows):
        raise SystemExit("Python and firmware INT8 outputs differ; see parity_report.json")


if __name__ == "__main__":
    main()
