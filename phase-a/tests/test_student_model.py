"""Tests for participant-safe preparation and the Tiny 1D CNN."""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

PHASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE_ROOT))

from student.config import ACTIVITY_CLASSES
from student.dataset_pipeline import DatasetSplit, normalize_from_training, split_subjects
from student.metrics import classification_metrics
from student.model import build_activity_model, model_resource_report
from preprocessing.uci_har_adapter import UciHarAdapter
from src.sensor_schema import SensorSchema


class TestStudentModel(unittest.TestCase):
    def test_model_output_and_named_primary_head(self):
        model = build_activity_model()
        self.assertEqual(model.output_shape, (None, 6))
        self.assertEqual(model.output_names, ["activity_class"])
        output = model(np.zeros((2, 100, 12), dtype=np.float32))
        self.assertTrue(np.allclose(tf.reduce_sum(output, axis=1).numpy(), 1.0))

    def test_resource_accounting_matches_parameters(self):
        model = build_activity_model()
        report = model_resource_report(model)
        self.assertEqual(report["parameter_count"], model.count_params())
        self.assertGreater(report["macs_per_window"], 0)
        self.assertGreater(report["activation_bytes_upper_bound"], 0)
        self.assertEqual(report["fp32_weights_bytes"], model.count_params() * 4)

    def test_subject_partitions_are_disjoint_and_complete(self):
        root = PHASE_ROOT / "datasets" / "raw" / "uci_har"
        schema = SensorSchema.load_from_yaml(PHASE_ROOT / "config" / "sensor_schema.yaml")
        adapter = UciHarAdapter(root, schema)
        groups = split_subjects(adapter)
        all_ids = [subject for values in groups.values() for subject in values]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), set(adapter.list_participants()))

    def test_normalization_uses_masked_training_values_only(self):
        x_train = np.zeros((1, 2, 12), dtype=np.float32)
        x_train[0, :, 0] = [1.0, 3.0]
        x_train[0, :, 6] = 1.0
        x_val = np.zeros((1, 2, 12), dtype=np.float32)
        x_val[0, :, 0] = [1000.0, 1000.0]
        x_val[0, :, 6] = 1.0
        train = DatasetSplit(x_train, np.array([0]), ["sub_a"])
        val = DatasetSplit(x_val, np.array([0]), ["sub_b"])
        means, _ = normalize_from_training(train, val)
        self.assertAlmostEqual(float(means[0]), 2.0)
        self.assertTrue(np.allclose(val.x[:, :, 0], 998.0))

    def test_metrics_report_six_named_classes(self):
        result = classification_metrics(np.array([0, 1, 1]), np.array([0, 0, 1]), ACTIVITY_CLASSES)
        self.assertEqual(len(result["per_class"]), 6)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
