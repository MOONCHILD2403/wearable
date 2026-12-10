#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python3 virtual-watch/scripts/export_test_vectors.py
python3 -m unittest discover -s virtual-watch/tests -v
docker compose -f virtual-watch/docker-compose.yml build firmware-build
docker compose -f virtual-watch/docker-compose.yml run --rm firmware-build
docker compose -f virtual-watch/docker-compose.yml run --rm renode-test
python3 virtual-watch/scripts/evaluate_parity.py
python3 -m unittest discover -s virtual-watch/tests -v
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("virtual-watch/firmware/build/memory_report.json").read_text())
assert report["execution_measurements"]["renode_boot_and_inference"] is True
assert report["tensor_arena"]["used_bytes"] is not None
assert report["parity"]["exact_output_matches"] == 6
assert report["parity"]["predicted_class_matches"] == 6
pipeline = report["integrated_pipeline"]
assert pipeline["fixed_memory_in_linker_ram"]
assert pipeline["sensor_ring_bytes"] > 0
assert pipeline["event_context_bytes"] > 0
assert pipeline["static_ram_headroom_after_link_bytes"] > 0
assert report["inference_profile"]["cpu_cycle_count"] is None
print("BUILD_AND_RENODE_INTEGRATION=OK")
PY
