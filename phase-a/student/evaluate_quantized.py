"""Compare the FP32 and fully quantized models on identical held-out subjects."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from student.config import ACTIVITY_CLASSES, ARTIFACT_ROOT, CHECKPOINT_ROOT, RAW_DATA_ROOT, SCHEMA_PATH  # noqa: E402
from student.dataset_pipeline import load_split, make_adapter, normalize_from_training  # noqa: E402
from student.metrics import classification_metrics  # noqa: E402
from student.quantize import REPORT_PATH, TFLITE_PATH  # noqa: E402

FP32_MODEL_PATH = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_fp32.keras"


def run_tflite(model_content: bytes, x: np.ndarray) -> tuple[np.ndarray, dict]:
    interpreter = tf.lite.Interpreter(
        model_content=model_content,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    scale, zero_point = input_detail["quantization_parameters"]["scales"][0], input_detail["quantization_parameters"]["zero_points"][0]
    output_scale, output_zero = output_detail["quantization_parameters"]["scales"][0], output_detail["quantization_parameters"]["zero_points"][0]
    outputs = np.empty((len(x), output_detail["shape"][-1]), dtype=np.float32)
    for index, window in enumerate(x):
        quantized = np.clip(np.rint(window / scale + zero_point), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], quantized[np.newaxis, ...])
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])[0].astype(np.float32)
        outputs[index] = (output - output_zero) * output_scale
    return outputs, {"input_scale": float(scale), "input_zero_point": int(zero_point), "output_scale": float(output_scale), "output_zero_point": int(output_zero)}


def main() -> None:
    if not TFLITE_PATH.is_file() or not FP32_MODEL_PATH.is_file():
        raise FileNotFoundError("Run student.quantize first to create the INT8 model")
    report_path = ARTIFACT_ROOT / "student_evaluation_report.json"
    fp32_report = json.loads(report_path.read_text(encoding="utf-8"))
    partitions = fp32_report["split_subjects"]
    adapter = make_adapter(RAW_DATA_ROOT, SCHEMA_PATH)
    train = load_split(adapter, partitions["train"], "train")
    validation = load_split(adapter, partitions["validation"], "validation")
    test = load_split(adapter, partitions["test"], "test")
    normalize_from_training(train, validation, test)

    fp32_model = tf.keras.models.load_model(FP32_MODEL_PATH)
    fp32_probabilities = fp32_model.predict(test.x, batch_size=128, verbose=0)
    quantized_bytes = TFLITE_PATH.read_bytes()
    int8_probabilities, io_quantization = run_tflite(quantized_bytes, test.x)
    y_fp32 = fp32_probabilities.argmax(axis=1)
    y_int8 = int8_probabilities.argmax(axis=1)
    reference_metrics = classification_metrics(test.y, y_fp32, ACTIVITY_CLASSES)
    quantized_metrics = classification_metrics(test.y, y_int8, ACTIVITY_CLASSES)
    agreement = y_fp32 == y_int8
    error = int8_probabilities - fp32_probabilities
    abs_error = np.abs(error)
    worst_window = int(np.argmax(np.max(abs_error, axis=1)))
    worst_class = int(np.argmax(abs_error[worst_window]))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report.update({
        "test_evaluation": {
            "same_test_windows_as_fp32": True,
            "test_subjects": partitions["test"],
            "test_window_count": int(len(test.y)),
            "fp32": reference_metrics,
            "int8": quantized_metrics,
            "accuracy_change_percentage_points": float((quantized_metrics["accuracy"] - reference_metrics["accuracy"]) * 100),
            "macro_f1_change": float(quantized_metrics["macro_f1"] - reference_metrics["macro_f1"]),
            "prediction_agreement": {
                "count": int(agreement.sum()),
                "total": int(len(agreement)),
                "fraction": float(agreement.mean()),
                "percent": float(agreement.mean() * 100),
                "fp32_vs_int8_confusion_matrix": np.bincount(y_fp32 * len(ACTIVITY_CLASSES) + y_int8, minlength=len(ACTIVITY_CLASSES) ** 2).reshape(len(ACTIVITY_CLASSES), len(ACTIVITY_CLASSES)).tolist(),
            },
            "probability_error": {
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "max_absolute_error": float(np.max(np.abs(error))),
                "absolute_error_percentiles": {
                    str(percentile): float(np.percentile(abs_error, percentile))
                    for percentile in (50, 90, 95, 99, 100)
                },
                "mean_absolute_error_per_class": np.mean(np.abs(error), axis=0).tolist(),
                "mean_max_probability_change_per_window": float(np.mean(np.max(np.abs(error), axis=1))),
                "worst_case": {
                    "test_window_index": worst_window,
                    "true_class": ACTIVITY_CLASSES[int(test.y[worst_window])],
                    "fp32_predicted_class": ACTIVITY_CLASSES[int(y_fp32[worst_window])],
                    "int8_predicted_class": ACTIVITY_CLASSES[int(y_int8[worst_window])],
                    "probability_class_with_largest_error": ACTIVITY_CLASSES[worst_class],
                    "fp32_probability": float(fp32_probabilities[worst_window, worst_class]),
                    "int8_probability": float(int8_probabilities[worst_window, worst_class]),
                    "absolute_error": float(abs_error[worst_window, worst_class]),
                },
                "interpretation": "Absolute differences between dequantized INT8 softmax probabilities and FP32 softmax probabilities on the same windows.",
            },
            "io_quantization": io_quantization,
        },
        "latency_ram_energy": "Not measured; reserved for the firmware profiling stage.",
    })
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_evaluation"], indent=2))


if __name__ == "__main__":
    main()
