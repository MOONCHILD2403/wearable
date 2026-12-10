#!/usr/bin/env python3
"""Report linker image footprint; runtime tensor arena use comes from UART."""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

elf_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])
size_output = subprocess.check_output(["arm-zephyr-eabi-size", str(elf_path)], text=True)
rows = [line.split() for line in size_output.splitlines() if line.strip()]
if len(rows) < 2 or rows[-1][0].lower() == "text":
    raise SystemExit(f"Unexpected size output: {size_output}")
text_bytes, data_bytes, bss_bytes = map(int, rows[-1][:3])
build_log = report_path.parent / "zephyr-build.log"
build_text = build_log.read_text(encoding="utf-8", errors="replace") if build_log.exists() else ""
flash_region = re.search(r"^\s*FLASH:\s+(\d+)\s+B", build_text, re.MULTILINE)
ram_region = re.search(r"^\s*RAM:\s+(\d+)\s+B", build_text, re.MULTILINE)
if not flash_region or not ram_region:
    raise SystemExit("Could not find Zephyr linker FLASH/RAM region usage in zephyr-build.log")
linker_flash_bytes, linker_ram_bytes = int(flash_region.group(1)), int(ram_region.group(1))
schema_path = Path("/workspace/phase-a/config/sensor_schema.yaml")
schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
duration_s = 20


def buffer_sizing(include_on_demand):
    modalities = {}
    total = 0
    for name, definition in schema["modalities"].items():
        if definition.get("on_demand", False) and not include_on_demand:
            continue
        channels = len(definition["channels"])
        # CircularModalityBuffer stores int64 timestamps, float32 samples, and
        # one uint8 quality code per channel (see phase-a/buffering/circular_buffer.py).
        samples = math.floor(float(definition["sampling_rate_hz"]) * duration_s) + 1
        byte_count = samples * (8 + channels * (4 + 1))
        modalities[name] = {"rate_hz": definition["sampling_rate_hz"], "channels": channels,
                            "samples_worst_case": samples, "bytes": byte_count}
        total += byte_count
    return {"duration_seconds": duration_s, "modalities": modalities, "total_bytes": total}


continuous_buffer = buffer_sizing(include_on_demand=False)
all_schema_buffer = buffer_sizing(include_on_demand=True)
ram_limit = 256 * 1024
static_ram = data_bytes + bss_bytes
report = {
    "target": "nRF52840 / Cortex-M4F",
    "zephyr_toolchain": (report_path.parent / "toolchain.txt").read_text(encoding="utf-8").strip(),
    "memory_limits_bytes": {"flash": 1024 * 1024, "sram": ram_limit},
    "firmware_image_bytes": {"text": text_bytes, "data": data_bytes, "bss": bss_bytes,
                              "flash_estimate_text_plus_data": text_bytes + data_bytes,
                              "static_ram_data_plus_bss": static_ram,
                              "linker_flash_region_used": linker_flash_bytes,
                              "linker_ram_region_used": linker_ram_bytes},
    "tensor_arena": {"reserved_bytes": 64 * 1024, "used_bytes": None,
                     "used_bytes_source": "UART runtime report after successful AllocateTensors"},
    "execution_measurements": {"mcu_latency": None, "energy": None},
    "schema_circular_buffer": {
        "basis": "20s x sampling rate x schema channels; int64 timestamp/sample, float32 data/channel, uint8 quality/channel; excludes allocator/object overhead",
        "always_on_modalities": continuous_buffer,
        "all_modalities_including_on_demand": all_schema_buffer,
        "firmware_plus_always_on_buffer_bytes": None,
        "firmware_plus_all_schema_buffer_bytes": None,
        "note": "Schema-only byte estimates are reference values. Do not add them to firmware RAM: Step 8 measures the actual fixed C++ ring and event-context allocation already included in linker RAM.",
    },
    "elf": str(elf_path.relative_to(Path("/workspace"))),
}
report["within_static_memory_limits"] = (
    text_bytes + data_bytes <= report["memory_limits_bytes"]["flash"] and
    static_ram <= report["memory_limits_bytes"]["sram"]
)
report["integrated_pipeline"] = {
    "sensor_ring_bytes": None,
    "event_context_bytes": None,
    "pipeline_object_bytes": None,
    "total_static_ram_includes_pipeline": True,
    "queue_capacity": 1,
    "queue_record_bytes": None,
    "note": "Runtime-reported sizeof values are merged after the Renode replay tests. Linker data+bss already includes the static pipeline, sensor rings, context slot, and metadata.",
}
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
if not report["within_static_memory_limits"]:
    raise SystemExit("Linked image exceeds the stated flash or SRAM budget")
