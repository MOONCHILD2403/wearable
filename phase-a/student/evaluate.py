"""Re-evaluate the saved FP32 student model on the recorded subject test split."""

import json
import sys
from pathlib import Path

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from student.config import ACTIVITY_CLASSES, ARTIFACT_ROOT, CHECKPOINT_ROOT, INPUT_CHANNELS, INPUT_SAMPLES, RAW_DATA_ROOT, SCHEMA_PATH
from student.dataset_pipeline import load_split, make_adapter, normalize_from_training
from student.metrics import classification_metrics
from student.model import model_resource_report


def main() -> None:
    report_path = ARTIFACT_ROOT / "student_evaluation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    adapter = make_adapter(RAW_DATA_ROOT, SCHEMA_PATH)
    partitions = report["split_subjects"]
    train = load_split(adapter, partitions["train"], "train")
    validation = load_split(adapter, partitions["validation"], "validation")
    test = load_split(adapter, partitions["test"], "test")
    normalize_from_training(train, validation, test)
    model_path = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_fp32.keras"
    model = tf.keras.models.load_model(model_path)
    probs = model.predict(test.x, verbose=0)
    report["test"] = classification_metrics(test.y, probs.argmax(axis=1), ACTIVITY_CLASSES)
    resources = model_resource_report(model, INPUT_SAMPLES, INPUT_CHANNELS)
    resources["deployment_size_bytes"] = model_path.stat().st_size
    report["model_resources"] = resources
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "test": report["test"], "model_resources": resources}, indent=2))


if __name__ == "__main__":
    main()
