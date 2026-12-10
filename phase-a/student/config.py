"""Training and input configuration for the UCI HAR benchmark."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = PROJECT_ROOT / "datasets" / "raw"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
CHECKPOINT_ROOT = PROJECT_ROOT / "student" / "checkpoints"
SCHEMA_PATH = PROJECT_ROOT / "config" / "sensor_schema.yaml"

ACTIVITY_CLASSES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)
INPUT_SAMPLES = 100
SIGNAL_CHANNELS = 6
INPUT_CHANNELS = SIGNAL_CHANNELS * 2  # six signals followed by six validity masks
SEED = 42
TEST_SUBJECT_RATIO = 0.20
VALIDATION_RATIO_OF_REMAINING = 0.20
EPOCHS = 60
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
