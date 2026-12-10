"""Create reproducible participant-level split manifests from local datasets.

No windows are generated here. Participants are assigned before any overlapping
windowing so recordings from one participant cannot cross partitions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PHASE_A_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PHASE_A_ROOT.parent
sys.path.insert(0, str(PHASE_A_ROOT))

from preprocessing.pamap2_adapter import Pamap2Adapter  # noqa: E402
from preprocessing.uci_har_adapter import UciHarAdapter  # noqa: E402
from preprocessing.wesad_adapter import WesadAdapter  # noqa: E402
from preprocessing.bidsleep_adapter import BIDSleepAdapter  # noqa: E402
from preprocessing.ppg_dalia_adapter import PpgDaliaAdapter  # noqa: E402
from preprocessing.dataset_sources import load_dataset_sources  # noqa: E402
from src.sensor_schema import SensorSchema  # noqa: E402


SEED = 42
TEST_RATIO = 0.20
VALIDATION_RATIO_OF_REMAINING = 0.20
OUTPUT_PATH = PHASE_A_ROOT / "artifacts" / "participant_split_manifests.json"


def split_participants(participants: list[str], seed: int = SEED) -> dict[str, list[str]]:
    """Match the existing UCI HAR split policy for each dataset independently."""
    participants = sorted(participants)
    if len(participants) < 3:
        raise ValueError("At least three participants are needed for train/validation/test")

    rng = np.random.RandomState(seed)
    shuffled = participants.copy()
    rng.shuffle(shuffled)
    n_test = max(1, int(round(len(shuffled) * TEST_RATIO)))
    test = sorted(shuffled[:n_test])

    remaining = sorted(shuffled[n_test:])
    validation_rng = np.random.RandomState(seed + 1)
    validation_rng.shuffle(remaining)
    n_validation = max(1, int(round(len(remaining) * VALIDATION_RATIO_OF_REMAINING)))
    validation = sorted(remaining[:n_validation])
    train = sorted(remaining[n_validation:])

    groups = {"train": train, "validation": validation, "test": test}
    group_sets = [set(group) for group in groups.values()]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Participant leakage across partitions")
    if set.union(*group_sets) != set(participants):
        raise RuntimeError("Split does not cover every participant exactly once")
    return groups


def main() -> None:
    schema = SensorSchema.load_from_yaml(PHASE_A_ROOT / "config" / "sensor_schema.yaml")
    sources = load_dataset_sources()
    existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8")) if OUTPUT_PATH.is_file() else None
    dataset_specs = {
        "uci_har": {
            "adapter": UciHarAdapter(Path(sources["uci_har"]["root"]), schema),
            "task": "activity_class",
            "label_space": [
                "WALKING",
                "WALKING_UPSTAIRS",
                "WALKING_DOWNSTAIRS",
                "SITTING",
                "STANDING",
                "LAYING",
            ],
        },
        "pamap2": {
            "adapter": Pamap2Adapter(Path(sources["pamap2"]["root"]), schema),
            "task": "pamap2_activity",
            "label_space": "PAMAP2_ACTIVITIES (native adapter mapping)",
        },
        "wesad": {
            "adapter": WesadAdapter(Path(sources["wesad"]["root"]), schema),
            "task": "wesad_affect",
            "label_space": ["BASELINE", "STRESS", "AMUSEMENT", "MEDITATION"],
        },
        "bidsleep": {
            "adapter": BIDSleepAdapter(Path(sources["bidsleep"]["root"]), schema,
                                        label_source=sources["bidsleep"]["label_source"],
                                        timezone=sources["bidsleep"]["timezone"]),
            "task": "sleep_stage",
            "label_space": ["WAKE", "N1", "N2", "N3", "REM", "UNKNOWN"],
        },
        "ppg_dalia": {
            "adapter": PpgDaliaAdapter(Path(sources["ppg_dalia"]["archive"]), schema,
                                       internal_root=sources["ppg_dalia"]["internal_root"]),
            "task": "heart_rate_regression",
            "label_space": "ECG-derived HR in BPM, one target per 8-second window with 2-second shift",
        },
    }

    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "test_ratio": TEST_RATIO,
        "validation_ratio_of_remaining": VALIDATION_RATIO_OF_REMAINING,
        "policy": "participant split before overlapping window generation",
        "normalization_policy": "fit per task using training participants only",
        "datasets": {},
    }
    for name, spec in dataset_specs.items():
        adapter = spec["adapter"]
        participants = adapter.list_participants()
        groups = split_participants(participants)
        if existing and name in existing.get("datasets", {}):
            old = existing["datasets"][name]
            if old.get("splits") != groups or old.get("participants") != sorted(participants):
                raise RuntimeError(f"Refusing to change the existing {name} participant split")
        manifest["datasets"][name] = {
            "task": spec["task"],
            "label_space": spec["label_space"],
            "participant_count": len(participants),
            "participants": sorted(participants),
            "splits": groups,
        }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    for name, entry in manifest["datasets"].items():
        counts = {key: len(value) for key, value in entry["splits"].items()}
        print(f"{name}: {counts}")


if __name__ == "__main__":
    main()
