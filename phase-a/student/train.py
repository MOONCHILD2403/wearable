"""Train and evaluate the FP32 UCI HAR Tiny 1D CNN."""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from student.config import (  # noqa: E402
    ACTIVITY_CLASSES, ARTIFACT_ROOT, BATCH_SIZE, CHECKPOINT_ROOT, EPOCHS,
    INPUT_CHANNELS, INPUT_SAMPLES, LEARNING_RATE, RAW_DATA_ROOT, SCHEMA_PATH, SEED,
)
from student.dataset_pipeline import load_split, make_adapter, normalize_from_training, split_subjects  # noqa: E402
from student.metrics import classification_metrics  # noqa: E402
from student.model import build_activity_model, model_resource_report  # noqa: E402


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    adapter = make_adapter(RAW_DATA_ROOT, SCHEMA_PATH)
    participants = split_subjects(adapter)
    splits = {name: load_split(adapter, subjects, name) for name, subjects in participants.items()}
    means, scales = normalize_from_training(splits["train"], splits["validation"], splits["test"])

    model = build_activity_model(INPUT_SAMPLES, INPUT_CHANNELS, len(ACTIVITY_CLASSES))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    classes = np.arange(len(ACTIVITY_CLASSES))
    counts = np.bincount(splits["train"].y, minlength=len(classes)).astype(np.float64)
    class_weights = {int(i): float(len(splits["train"].y) / (len(classes) * max(1, counts[i]))) for i in classes}

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    best_path = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(
        splits["train"].x, splits["train"].y,
        validation_data=(splits["validation"].x, splits["validation"].y),
        epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weights,
        callbacks=callbacks, verbose=2,
    )
    model = tf.keras.models.load_model(best_path)
    probabilities = model.predict(splits["test"].x, batch_size=BATCH_SIZE, verbose=0)
    test_metrics = classification_metrics(splits["test"].y, probabilities.argmax(axis=1), ACTIVITY_CLASSES)

    final_path = CHECKPOINT_ROOT / "tiny_1d_cnn_uci_har_fp32.keras"
    model.save(final_path)
    resources = model_resource_report(model, INPUT_SAMPLES, INPUT_CHANNELS)
    resources["deployment_size_bytes"] = final_path.stat().st_size
    report = {
        "benchmark": "UCI HAR",
        "task": "six-class activity recognition",
        "primary_output": "activity_class",
        "event_detection": "separate DSP trigger baseline; no learned event head",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "split_subjects": participants,
        "split_window_counts": {name: int(len(split.y)) for name, split in splits.items()},
        "normalization": {"fit_on": "valid training samples only", "means": means.tolist(), "scales": scales.tolist()},
        "training": {
            "epochs_run": len(history.history["loss"]),
            "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
            "best_validation_loss": float(np.min(history.history["val_loss"])),
            "class_weights": {ACTIVITY_CLASSES[int(k)]: v for k, v in class_weights.items()},
        },
        "test": test_metrics,
        "model_resources": resources,
        "latency_energy": {"status": "not measured", "note": "No hardware or validated simulation measurement was performed."},
        "model_path": str(final_path.relative_to(PROJECT_ROOT)),
    }
    report_path = ARTIFACT_ROOT / "student_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "model": str(final_path), "test": test_metrics, "resources": resources}, indent=2))


if __name__ == "__main__":
    main()
