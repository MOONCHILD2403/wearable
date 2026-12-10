"""Regression checks for multitask TFLite export and isolated Renode integration."""

import json
import re
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "phase-a" / "artifacts"
MODEL = ROOT / "phase-a" / "student" / "slip_multitask_int8.tflite"
VECTOR_DATA = ROOT / "virtual-watch" / "firmware_multitask" / "testdata" / "multitask_heldout_int8.npz"
MODEL_HEADER = ROOT / "virtual-watch" / "firmware_multitask" / "generated" / "student_model_int8.h"
FIRMWARE_REPORT = ARTIFACTS / "slip_multitask_firmware_validation.json"


class TestMultitaskQuantizedDeployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.quant = json.loads((ARTIFACTS / "slip_multitask_quantization_report.json").read_text(encoding="utf-8"))
        cls.evaluation = json.loads((ARTIFACTS / "slip_multitask_quantization_evaluation.json").read_text(encoding="utf-8"))
        cls.firmware = json.loads(FIRMWARE_REPORT.read_text(encoding="utf-8"))

    def test_strict_integer_operator_and_train_only_calibration(self):
        self.assertEqual(self.quant["representative_splits"], ["train"])
        self.assertEqual(self.quant["float_operators"], 0)
        self.assertGreater(self.quant["representative_count"], 0)
        self.assertGreater(self.quant["deployed_parameter_count_including_heads"], 0)
        self.assertGreater(self.quant["macs_per_window"], 0)
        tensor_types = {d["dtype"] for d in self.quant["tensor_details"] if d.get("dtype")}
        self.assertTrue(tensor_types)
        self.assertTrue(all("numpy.int8" in dtype for dtype in tensor_types))

    def test_int8_tflite_inputs_outputs_and_heldout_inference(self):
        self.assertTrue(MODEL.is_file())
        interpreter = tf.lite.Interpreter(
            model_path=str(MODEL),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        interpreter.allocate_tensors()
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        self.assertEqual(len(inputs), 2)
        self.assertEqual(len(outputs), 4)
        self.assertTrue(all(item["dtype"] == np.int8 for item in inputs + outputs))
        task_by_index = [row["task"] for row in json.loads(
            (ARTIFACTS / "slip_multitask_firmware_vectors.json").read_text(encoding="utf-8")
        )["windows"]]
        agreed = 0
        with np.load(VECTOR_DATA) as vectors:
            for index in (0, 3, 6, 18, 23):
                for input_index, detail in enumerate(inputs):
                    interpreter.set_tensor(detail["index"], vectors["inputs"][index, input_index].reshape(detail["shape"]))
                interpreter.invoke()
                self.assertTrue(all(np.isfinite(interpreter.get_tensor(d["index"])).all() for d in outputs))
                expected_key = {"uci_har": "expected_uci_har", "pamap2": "expected_pamap2",
                                "sleep": "expected_sleep", "heart_rate": "expected_heart_rate"}[task_by_index[index]]
                expected = vectors[expected_key][index]
                match = [d for d in outputs if int(d["shape"][-1]) == len(expected)]
                self.assertEqual(len(match), 1)
                actual = interpreter.get_tensor(match[0]["index"])[0]
                delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
                self.assertLessEqual(int(delta.max()), 1, f"INT8 output exceeds one LSB for vector {index}")
                if task_by_index[index] == "heart_rate":
                    agreed += int(int(delta.max()) <= 2)
                else:
                    agreed += int(int(np.argmax(actual)) == int(np.argmax(expected)))
        self.assertEqual(agreed, 4, "Expected the documented one-LSB UCI HAR argmax discrepancy")

    def test_export_header_contains_exact_tflite_payload(self):
        header = MODEL_HEADER.read_text(encoding="ascii")
        payload = re.search(r"g_student_multitask_int8\[\] = \{(.*?)\};", header, re.S)
        self.assertIsNotNone(payload)
        encoded = bytes(int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{2})", payload.group(1)))
        self.assertEqual(encoded, MODEL.read_bytes())

    def test_quantized_metrics_use_same_locked_test_windows(self):
        self.assertTrue(self.evaluation["same_windows_for_fp32_and_int8"])
        for task in ("uci_har", "pamap2", "sleep"):
            result = self.evaluation["tasks"][task]
            self.assertEqual(result["fp32"]["samples"], result["int8"]["samples"])
            self.assertEqual(len(result["int8"]["confusion_matrix"]), len(result["int8"]["per_class"]))
        self.assertIn("quantization_error_mae_vs_fp32", self.evaluation["tasks"]["heart_rate"])

    def test_renode_build_arena_and_known_prediction_mismatch_are_recorded(self):
        self.assertTrue(self.firmware["build_status"])
        self.assertTrue(self.firmware["deployment_build_memory_status"])
        self.assertTrue(self.firmware["fits_flash"] and self.firmware["fits_sram"])
        self.assertEqual(self.firmware["tensor_arena"]["used_bytes_renode"], 35840)
        heldout = self.firmware["heldout_vectors"]
        self.assertEqual(heldout["count"], 26)
        self.assertEqual(heldout["task_prediction_or_hr_tolerance_match_count"], 25)
        self.assertEqual(heldout["task_prediction_mismatch_mask_hex"], "0x00000008")
        self.assertEqual(heldout["source_split"], "test participants only")
        self.assertIsNone(self.firmware["physical_board_latency_or_energy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
