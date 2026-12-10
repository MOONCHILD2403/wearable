"""Tests for full integer conversion artifacts and TFLite inference."""

import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

PHASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE_ROOT))

from student.quantize import HEADER_PATH, REPORT_PATH, TFLITE_PATH, convert_model, inspect_tflite
from student.model import build_activity_model


class TestStudentQuantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.model_content = TFLITE_PATH.read_bytes()

    def test_full_integer_converter_path(self):
        model = build_activity_model()
        reps = np.random.RandomState(13).normal(size=(4, 100, 12)).astype(np.float32)
        converted = convert_model(model, reps)
        info = inspect_tflite(converted, model)
        self.assertEqual(info["input"]["dtype"], "int8")
        self.assertEqual(info["output"]["dtype"], "int8")
        self.assertEqual(info["activation_tensor_types"], ["int8"])
        self.assertEqual(info["weight_tensor_types"], ["int8"])

    def test_calibration_provenance_is_train_only(self):
        calibration = self.report["calibration"]
        self.assertFalse(calibration["validation_or_test_used"])
        self.assertTrue(calibration["all_training_participants_represented"])
        fp32 = json.loads((PHASE_ROOT / "artifacts" / "student_evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(set(calibration["participants"]), set(fp32["split_subjects"]["train"]))
        self.assertFalse(set(calibration["participants"]) & set(fp32["split_subjects"]["validation"]))
        self.assertFalse(set(calibration["participants"]) & set(fp32["split_subjects"]["test"]))

    def test_saved_tflite_runs_int8_inference(self):
        interpreter = tf.lite.Interpreter(
            model_content=self.model_content,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]
        self.assertEqual(input_detail["dtype"], np.int8)
        self.assertEqual(output_detail["dtype"], np.int8)
        interpreter.set_tensor(input_detail["index"], np.zeros(input_detail["shape"], dtype=np.int8))
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])
        self.assertEqual(output.shape, (1, 6))
        self.assertTrue(np.isfinite(output).all())

    def test_report_tensor_and_operator_types(self):
        self.assertEqual(self.report["input"]["dtype"], "int8")
        self.assertEqual(self.report["output"]["dtype"], "int8")
        self.assertEqual(self.report["activation_tensor_types"], ["int8"])
        self.assertEqual(self.report["weight_tensor_types"], ["int8"])
        self.assertTrue(self.report["tflm_compatibility"]["all_operators_in_tflm_builtin_allowlist"])
        self.assertGreater(self.report["tflite_file_size_bytes"], 0)

    def test_c_header_contains_exact_model_bytes(self):
        header = HEADER_PATH.read_text(encoding="ascii")
        payload = re.search(r"g_model_int8\[\] = \{(.*?)\};", header, re.S)
        self.assertIsNotNone(payload)
        values = re.findall(r"0x([0-9a-fA-F]{2})", payload.group(1))
        self.assertEqual(bytes(int(value, 16) for value in values), self.model_content)
        self.assertIn(f"g_model_int8_len = {len(self.model_content)}", header)

    def test_test_set_prediction_agreement_was_recorded(self):
        result = self.report["test_evaluation"]
        self.assertTrue(result["same_test_windows_as_fp32"])
        self.assertEqual(result["prediction_agreement"]["total"], result["test_window_count"])
        self.assertGreaterEqual(result["prediction_agreement"]["fraction"], 0.0)
        self.assertLessEqual(result["prediction_agreement"]["fraction"], 1.0)
        self.assertGreaterEqual(result["prediction_agreement"]["fraction"], 0.95)
        self.assertIn("max_absolute_error", result["probability_error"])
        self.assertIn("worst_case", result["probability_error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
