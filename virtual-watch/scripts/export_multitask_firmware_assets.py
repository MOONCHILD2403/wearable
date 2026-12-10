"""Export held-out INT8 parity vectors and the multitask TFLite C header."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "slip_emb"
MODEL = ROOT / "phase-a" / "student" / "slip_multitask_int8.tflite"
DEST = ROOT / "virtual-watch" / "firmware_multitask" / "generated"
TESTDATA = ROOT / "virtual-watch" / "firmware_multitask" / "testdata"
REPORT = ROOT / "phase-a" / "artifacts" / "slip_multitask_quantization_report.json"
OUTPUT_REPORT = ROOT / "phase-a" / "artifacts" / "slip_multitask_firmware_vectors.json"
CLASSES = {
    "uci_har": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"],
    "pamap2": ["LYING", "SITTING", "STANDING", "WALKING", "RUNNING", "CYCLING", "NORDIC_WALKING",
                "WATCHING_TV", "COMPUTER_WORK", "CAR_DRIVING", "ASCENDING_STAIRS", "DESCENDING_STAIRS",
                "VACUUM_CLEANING", "IRONING", "FOLDING_LAUNDRY", "HOUSE_CLEANING", "PLAYING_SOCCER", "ROPE_JUMPING"],
    "sleep": ["WAKE", "N1", "N2", "N3", "REM"],
}


def _inputs(interpreter):
    return {"signal" if "signal" in d["name"] else "valid": d for d in interpreter.get_input_details()}


def _outputs(interpreter):
    result = {}
    for d in interpreter.get_output_details():
        dims = tuple(d["shape"])
        key = {(1, 6): "uci_har", (1, 18): "pamap2", (1, 5): "sleep", (1, 1): "heart_rate"}.get(dims)
        if key:
            result[key] = d
    if len(result) != 4:
        raise RuntimeError(f"Expected four INT8 outputs, got {list(result)}")
    return result


def _quantize(x, detail):
    scale, zero = detail["quantization"]
    return np.clip(np.rint(x / scale + zero), -128, 127).astype(np.int8)


def _load_candidates(dataset, task, class_id=None):
    candidates = []
    for path in sorted((CACHE / dataset / "test").glob("*/*.npz")):
        participant = path.parents[0].name
        with np.load(path, allow_pickle=False) as d:
            signals = d["signal"].astype(np.float32)
            masks = np.unpackbits(d["valid_mask_packed"], axis=1, count=2560).reshape(-1, 10, 256).astype(np.float32)
            if task in ("uci_har", "pamap2"):
                keep = d["activity_task"].astype(str) == task
                labels = d["activity"]
            elif task == "sleep":
                keep = d["sleep_mask"].astype(bool)
                labels = d["sleep"]
            else:
                keep = d["heart_rate_mask"].astype(bool)
                labels = d["heart_rate"]
            indices = np.flatnonzero(keep)
            if class_id is not None:
                indices = indices[labels[indices] == class_id]
            for index in indices[:32]:
                candidates.append({"dataset": dataset, "task": task, "participant": participant,
                                   "window_index": int(index), "class_id": int(labels[index]) if task != "heart_rate" else None,
                                   "label": (CLASSES[task][int(labels[index])] if task in CLASSES else
                                             CLASSES["pamap2"][int(labels[index])] if task == "pamap2" else "HEART_RATE"),
                                   "heart_rate_bpm": float(d["heart_rate"][index]) if task == "heart_rate" else None,
                                   "signal": signals[index].copy(), "valid": masks[index].copy()})
    return candidates


def _select():
    rows = []
    for task in CLASSES:
        dataset = "bidsleep" if task == "sleep" else task
        seen = set()
        for candidate in _load_candidates(dataset, task):
            class_id = candidate["class_id"]
            if class_id not in seen:
                rows.append(candidate)
                seen.add(class_id)
        expected = range(len(CLASSES[task]))
        missing = sorted(set(expected) - seen)
        if task == "pamap2" and missing:
            # Keep every class available in the locked held-out participants.
            pass
        elif missing:
            raise RuntimeError(f"No held-out {task} windows for classes {missing}")
    # Ten HR windows spread across PPG-DaLiA held-out participants.
    candidates = _load_candidates("ppg_dalia", "heart_rate")
    by_subject = {}
    for row in candidates:
        by_subject.setdefault(row["participant"], row)
    rows.extend(list(by_subject.values())[:10])
    return rows


def _c_array(name, rows, width):
    body = ",\n".join("  {" + ",".join(str(int(v)) for v in row) + "}" for row in rows)
    return f"static const int8_t {name}[{len(rows)}][{width}] = {{\n{body}\n}};\n"


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    TESTDATA.mkdir(parents=True, exist_ok=True)
    model_bytes = MODEL.read_bytes()
    model_header = ["#pragma once", "#include <cstddef>", "#include <cstdint>",
                    "alignas(16) static const unsigned char g_student_multitask_int8[] = {"]
    for start in range(0, len(model_bytes), 16):
        model_header.append("  " + ",".join(f"0x{b:02x}" for b in model_bytes[start:start+16]) + ",")
    model_header.extend(["};", f"static constexpr size_t kStudentMultitaskModelBytes = {len(model_bytes)};"])
    (DEST / "student_model_int8.h").write_text("\n".join(model_header) + "\n", encoding="utf-8")
    interpreter = tf.lite.Interpreter(model_path=str(MODEL), num_threads=1)
    interpreter.allocate_tensors()
    input_details, output_details = _inputs(interpreter), _outputs(interpreter)
    rows = _select()
    packed_inputs, expected = [], {k: [] for k in output_details}
    for row in rows:
        values = {"signal": row["signal"][None, ...], "valid": row["valid"][None, ...]}
        quant_inputs = {key: _quantize(values[key], detail) for key, detail in input_details.items()}
        # Tensor index order is exactly the interpreter signature order.
        ordered = [None, None]
        for position, (key, detail) in enumerate(input_details.items()):
            ordered[position] = quant_inputs[key][0]
            interpreter.set_tensor(detail["index"], quant_inputs[key])
        interpreter.invoke()
        packed_inputs.append(np.stack(ordered))
        for task, detail in output_details.items():
            expected[task].append(interpreter.get_tensor(detail["index"])[0].copy())
    input_array = np.stack(packed_inputs).astype(np.int8).reshape(len(packed_inputs), 2, 2560)
    output_arrays = {key: np.stack(value).astype(np.int8) for key, value in expected.items()}
    np.savez_compressed(TESTDATA / "multitask_heldout_int8.npz", inputs=input_array,
                        expected_uci_har=output_arrays["uci_har"], expected_pamap2=output_arrays["pamap2"],
                        expected_sleep=output_arrays["sleep"], expected_heart_rate=output_arrays["heart_rate"])
    count = len(rows)
    lines = ["#pragma once", "#include <cstdint>", f"static constexpr int kStudentVectorCount = {count};",
             "static constexpr int kStudentInputBytes = 2560;",
             f"static const int8_t kStudentInputs[{count}][2][kStudentInputBytes] = {{"]
    for entry in input_array:
        lines.append("  {")
        for inp in entry:
            lines.append("    {" + ",".join(str(int(x)) for x in inp) + "},")
        lines.append("  },")
    lines.append("};")
    for task, width in (("uci_har", 6), ("pamap2", 18), ("sleep", 5), ("heart_rate", 1)):
        lines.append(_c_array("kExpected_" + task, output_arrays[task], width))
    labels = [row["label"] for row in rows]
    tasks = [row["task"] for row in rows]
    # Short ASCII labels keep the diagnostic header compact.
    lines.append(f"static const char* const kStudentVectorTask[{count}] = {{" + ",".join(json.dumps(x) for x in tasks) + "};")
    lines.append(f"static const char* const kStudentVectorLabel[{count}] = {{" + ",".join(json.dumps(x) for x in labels) + "};")
    true_ids = [-1 if row["class_id"] is None else row["class_id"] for row in rows]
    lines.append(f"static const int16_t kStudentVectorClass[{count}] = {{" + ",".join(map(str, true_ids)) + "};")
    (DEST / "multitask_test_vectors.h").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {"source": "held-out test participant cache only", "vector_count": count,
              "windows": [{k: v for k, v in row.items() if k not in ("signal", "valid")} for row in rows],
              "task_class_coverage": {task: sorted({r["class_id"] for r in rows if r["task"] == task}) for task in CLASSES},
              "pamap2_classes_absent_from_locked_test_split": sorted(set(range(18)) - {r["class_id"] for r in rows if r["task"] == "pamap2"}),
              "inputs_int8": {k: {"scale": float(v["quantization"][0]), "zero_point": int(v["quantization"][1]),
                                  "shape": v["shape"].tolist()} for k, v in input_details.items()},
              "outputs_int8": {k: {"scale": float(v["quantization"][0]), "zero_point": int(v["quantization"][1]),
                                   "shape": v["shape"].tolist()} for k, v in output_details.items()},
              "tflite_size_bytes": len(model_bytes), "embedded_vector_input_bytes": int(input_array.nbytes),
              "arrays": str(TESTDATA / "multitask_heldout_int8.npz")}
    OUTPUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
