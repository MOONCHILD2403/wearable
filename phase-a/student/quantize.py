"""Full-integer INT8 TensorFlow Lite conversion and C header export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from student.config import ARTIFACT_ROOT, CHECKPOINT_ROOT, RAW_DATA_ROOT, SCHEMA_PATH, SEED  # noqa: E402
from student.dataset_pipeline import load_split, make_adapter, normalize_from_training  # noqa: E402
from student.model import model_resource_report  # noqa: E402

FP32_MODEL_PATH = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_fp32.keras"
TFLITE_PATH = STUDENT_DIR / "model_int8.tflite"
HEADER_PATH = STUDENT_DIR / "model_int8.h"
REPORT_PATH = ARTIFACT_ROOT / "quantization_report.json"
CALIBRATION_EXAMPLES = 256

TFLM_BUILTIN_OPS = {
    "CONV_2D", "MAX_POOL_2D", "MEAN", "FULLY_CONNECTED", "SOFTMAX", "RESHAPE",
    "EXPAND_DIMS", "QUANTIZE", "DEQUANTIZE",
}


def select_calibration_examples(x: np.ndarray, window_subjects: list[str], count: int = CALIBRATION_EXAMPLES, seed: int = SEED) -> tuple[np.ndarray, list[str]]:
    """Select a deterministic, approximately balanced subset across train subjects."""
    if len(x) != len(window_subjects):
        raise ValueError("One subject ID is required for each training window")
    groups = sorted(set(window_subjects))
    if not groups:
        raise ValueError("Calibration set has no training participants")
    rng = np.random.RandomState(seed)
    base, remainder = divmod(min(count, len(x)), len(groups))
    selected = []
    selected_subjects = []
    for group_index, subject in enumerate(groups):
        indexes = np.flatnonzero(np.asarray(window_subjects) == subject)
        rng.shuffle(indexes)
        take = min(len(indexes), base + (1 if group_index < remainder else 0))
        selected.extend(indexes[:take].tolist())
        selected_subjects.append(subject)
    if len(selected) < min(count, len(x)):
        remaining = np.setdiff1d(np.arange(len(x)), np.asarray(selected, dtype=np.int64), assume_unique=False)
        rng.shuffle(remaining)
        selected.extend(remaining[:min(count, len(x)) - len(selected)].tolist())
    rng.shuffle(selected)
    return x[np.asarray(selected, dtype=np.int64)].astype(np.float32), selected_subjects


def convert_model(model: tf.keras.Model, representative_windows: np.ndarray) -> bytes:
    """Convert to a strict integer-only TFLite model with int8 I/O."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for window in representative_windows:
            yield [window[np.newaxis, ...].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def inspect_tflite(model_content: bytes, keras_model: tf.keras.Model) -> dict:
    interpreter = tf.lite.Interpreter(
        model_content=model_content,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()
    # Without default delegates this is the actual FlatBuffer operator list.
    ops = [op for op in interpreter._get_ops_details() if str(op["op_name"]) != "DELEGATE"]
    operator_names = [str(op["op_name"]) for op in ops]
    tensor_details = interpreter.get_tensor_details()
    tensors = []
    for tensor in tensor_details:
        quant = tensor.get("quantization_parameters", {})
        tensors.append({
            "index": int(tensor["index"]),
            "name": str(tensor["name"]),
            "shape": [int(v) for v in tensor["shape"]],
            "dtype": np.dtype(tensor["dtype"]).name,
            "scales": [float(v) for v in quant.get("scales", [])],
            "zero_points": [int(v) for v in quant.get("zero_points", [])],
            "quantized_dimension": int(quant.get("quantized_dimension", 0)),
        })
    tensor_by_index = {t["index"]: t for t in tensor_details}
    activation_indexes = set()
    weight_indexes = set()
    bias_indexes = set()
    for op in ops:
        inputs = [int(i) for i in op["inputs"] if int(i) >= 0]
        outputs = [int(i) for i in op["outputs"] if int(i) >= 0]
        if inputs:
            activation_indexes.add(inputs[0])
        activation_indexes.update(outputs)
        op_name = str(op["op_name"])
        if op_name in ("CONV_2D", "FULLY_CONNECTED"):
            if len(inputs) > 1:
                weight_indexes.add(inputs[1])
            if len(inputs) > 2:
                bias_indexes.add(inputs[2])
    weight_tensor_bytes = sum(
        int(np.prod(tensor_by_index[i]["shape"])) * np.dtype(tensor_by_index[i]["dtype"]).itemsize
        for i in weight_indexes
    )
    bias_tensor_bytes = sum(
        int(np.prod(tensor_by_index[i]["shape"])) * np.dtype(tensor_by_index[i]["dtype"]).itemsize
        for i in bias_indexes
    )
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    activation_tensor_details = [
        {"index": i, "name": str(tensor_by_index[i]["name"]), "dtype": np.dtype(tensor_by_index[i]["dtype"]).name}
        for i in sorted(activation_indexes)
    ]
    all_ops_supported = set(operator_names).issubset(TFLM_BUILTIN_OPS)
    resources = model_resource_report(keras_model)
    return {
        "input": {
            "name": str(input_detail["name"]),
            "shape": [int(v) for v in input_detail["shape"]],
            "dtype": np.dtype(input_detail["dtype"]).name,
            "scale": float(input_detail["quantization_parameters"]["scales"][0]),
            "zero_point": int(input_detail["quantization_parameters"]["zero_points"][0]),
        },
        "output": {
            "name": str(output_detail["name"]),
            "shape": [int(v) for v in output_detail["shape"]],
            "dtype": np.dtype(output_detail["dtype"]).name,
            "scale": float(output_detail["quantization_parameters"]["scales"][0]),
            "zero_point": int(output_detail["quantization_parameters"]["zero_points"][0]),
        },
        "tensor_details": tensors,
        "activation_tensor_types": sorted({np.dtype(tensor_by_index[i]["dtype"]).name for i in activation_indexes}),
        "activation_tensor_details": activation_tensor_details,
        "weight_tensor_types": sorted({np.dtype(tensor_by_index[i]["dtype"]).name for i in weight_indexes}),
        "bias_tensor_types": sorted({np.dtype(tensor_by_index[i]["dtype"]).name for i in bias_indexes}),
        "parameter_count": int(resources["parameter_count"]),
        "macs_per_window": int(resources["macs_per_window"]),
        "tflite_weight_tensor_bytes": int(weight_tensor_bytes),
        "tflite_bias_tensor_bytes": int(bias_tensor_bytes),
        "operator_list": operator_names,
        "tflm_compatibility": {
            "all_operators_in_tflm_builtin_allowlist": bool(all_ops_supported),
            "operators_missing_from_allowlist": sorted(set(operator_names) - TFLM_BUILTIN_OPS),
            "allowlist": sorted(TFLM_BUILTIN_OPS),
            "verification_scope": "Every emitted builtin is present in the TensorFlow Lite Micro mutable operator resolver and has a reference kernel for the model's INT8 path.",
            "cortex_m4f_note": "The graph uses builtins suitable for a Cortex-M4F TFLM build. CMSIS-NN acceleration is build/operator-shape dependent and has not been compiled or measured here.",
            "target_execution": "Not compiled or invoked on hardware/emulator; that verification belongs to Step 6.",
        },
    }


def write_c_header(model_content: bytes, path: Path = HEADER_PATH) -> None:
    lines = [
        "#ifndef PHASE_A_MODEL_INT8_H_",
        "#define PHASE_A_MODEL_INT8_H_",
        "",
        "#include <stdint.h>",
        "",
        "static const unsigned char g_model_int8[] = {",
    ]
    for start in range(0, len(model_content), 12):
        chunk = model_content[start:start + 12]
        lines.append("  " + ", ".join(f"0x{byte:02x}" for byte in chunk) + ",")
    lines.extend([
        "};",
        f"static const unsigned int g_model_int8_len = {len(model_content)};",
        "",
        "#endif  // PHASE_A_MODEL_INT8_H_",
        "",
    ])
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    if not FP32_MODEL_PATH.is_file():
        raise FileNotFoundError(f"FP32 checkpoint missing: {FP32_MODEL_PATH}")
    fp32_report = json.loads((ARTIFACT_ROOT / "student_evaluation_report.json").read_text(encoding="utf-8"))
    train_subjects = fp32_report["split_subjects"]["train"]
    if set(train_subjects) & (set(fp32_report["split_subjects"]["validation"]) | set(fp32_report["split_subjects"]["test"])):
        raise RuntimeError("Calibration participant list overlaps validation/test")

    adapter = make_adapter(RAW_DATA_ROOT, SCHEMA_PATH)
    train = load_split(adapter, train_subjects, "calibration_train")
    means, scales = normalize_from_training(train)
    if train.window_subjects is None:
        raise RuntimeError("Training windows lack participant provenance")
    representative_windows, calibration_subjects = select_calibration_examples(
        train.x, train.window_subjects, CALIBRATION_EXAMPLES, SEED
    )

    model = tf.keras.models.load_model(FP32_MODEL_PATH)
    model_content = convert_model(model, representative_windows)
    inspection = inspect_tflite(model_content, model)
    TFLITE_PATH.write_bytes(model_content)
    if inspection["input"]["dtype"] != "int8" or inspection["output"]["dtype"] != "int8":
        raise RuntimeError("Converter did not produce INT8 input and output tensors")
    if inspection["activation_tensor_types"] != ["int8"]:
        raise RuntimeError(f"Non-INT8 activation tensors found: {inspection['activation_tensor_details']}")
    if inspection["weight_tensor_types"] != ["int8"]:
        raise RuntimeError(f"Non-INT8 weight tensors found: {inspection['weight_tensor_types']}")
    if not inspection["tflm_compatibility"]["all_operators_in_tflm_builtin_allowlist"]:
        raise RuntimeError(f"TFLM unsupported operator(s): {inspection['tflm_compatibility']['operators_missing_from_allowlist']}")

    write_c_header(model_content, HEADER_PATH)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": "UCI HAR",
        "quantization": "post-training full integer INT8",
        "source_fp32_model": str(FP32_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "tflite_model": str(TFLITE_PATH.relative_to(PROJECT_ROOT)),
        "c_header": str(HEADER_PATH.relative_to(PROJECT_ROOT)),
        "tflite_file_size_bytes": len(model_content),
        "c_header_size_bytes": HEADER_PATH.stat().st_size,
        "calibration": {
            "source": "UCI HAR training participants only",
            "participants": calibration_subjects,
            "participant_count": len(calibration_subjects),
            "window_count": int(len(representative_windows)),
            "all_training_participants_represented": set(calibration_subjects) == set(train_subjects),
            "training_normalization_means": means.tolist(),
            "training_normalization_scales": scales.tolist(),
            "validation_or_test_used": False,
            "seed": SEED,
        },
        "resources": {
            "parameter_count": inspection["parameter_count"],
            "macs_per_window": inspection["macs_per_window"],
            "tflite_weight_tensor_bytes": inspection["tflite_weight_tensor_bytes"],
            "tflite_bias_tensor_bytes": inspection["tflite_bias_tensor_bytes"],
        },
        **inspection,
        "c_header_symbol": "g_model_int8",
        "latency_ram_energy": "Not measured; reserved for the firmware profiling stage.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("tflite_file_size_bytes", "c_header_size_bytes", "calibration", "resources", "input", "output", "activation_tensor_types", "weight_tensor_types", "bias_tensor_types", "operator_list", "tflm_compatibility")}, indent=2))


if __name__ == "__main__":
    main()
