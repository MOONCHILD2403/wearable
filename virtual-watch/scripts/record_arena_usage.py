#!/usr/bin/env python3
"""Merge arena use emitted by the firmware into its static footprint report."""
import json
import re
import sys
from pathlib import Path

log_path, report_path = map(Path, sys.argv[1:3])
log = log_path.read_text(encoding="utf-8", errors="replace")
robot_output = log_path.parent / "renode-results" / "robot_output.xml"
robot_text = robot_output.read_text(encoding="utf-8", errors="replace") if robot_output.exists() else ""
used = re.findall(r"TENSOR_ARENA used_bytes=(\d+) capacity_bytes=(\d+)", log)
if not used:
    raise SystemExit("No runtime tensor-arena measurement found in Renode UART log")
if "INFERENCE_STATUS=OK" not in log and "INFERENCE_STATUS=OK" not in robot_text:
    raise SystemExit("Renode log does not contain the successful inference marker")
used_bytes, capacity_bytes = map(int, used[-1])
if used_bytes <= 0 or used_bytes > capacity_bytes:
    raise SystemExit(f"Invalid tensor arena measurement: {used_bytes}/{capacity_bytes}")

report = json.loads(report_path.read_text(encoding="utf-8"))
report["tensor_arena"]["reserved_bytes"] = capacity_bytes
report["tensor_arena"]["used_bytes"] = used_bytes
report["tensor_arena"]["free_bytes_after_allocate"] = capacity_bytes - used_bytes
report["execution_measurements"]["renode_boot_and_inference"] = True

def parse_fields(line):
    return {key: value for key, value in re.findall(r"([a-z_]+)=([^\s,'\"}]+)", line)}

pipeline_lines = [line for line in log.splitlines() if "PIPELINE_STATUS " in line]
if not pipeline_lines:
    raise SystemExit("Renode log does not contain integrated PIPELINE_STATUS records")
pipeline_statuses = [parse_fields(line) for line in pipeline_lines]
last_status = pipeline_statuses[-1]
event_status = next((item for item in pipeline_statuses if item.get("queue_saturated") == "1"),
                    next((item for item in pipeline_statuses if item.get("events") == "1"), last_status))
required = ("sensor_ring_bytes", "event_context_bytes", "pipeline_object_bytes", "event_record_bytes")
if any(key not in last_status for key in required):
    raise SystemExit("Pipeline status is missing its fixed-memory accounting fields")
integrated = report.setdefault("integrated_pipeline", {})
integrated.update({
    "sensor_ring_bytes": int(last_status["sensor_ring_bytes"]),
    "event_context_bytes": int(last_status["event_context_bytes"]),
    "pipeline_object_bytes": int(last_status["pipeline_object_bytes"]),
    "event_record_bytes": int(last_status["event_record_bytes"]),
    "queue_capacity": 1,
    "queue_record_bytes": int(last_status["event_record_bytes"]),
    "queue_depth_final": int(last_status.get("queue_depth", "0")),
    "queue_saturated_count": int(event_status.get("queue_saturated", "0")),
    "context_overflow_count": int(event_status.get("context_overflow", "0")),
    "dsp_candidates": int(event_status.get("candidates", "0")),
    "events_created": int(event_status.get("events", "0")),
    "events_merged": int(event_status.get("merged", "0")),
    "records_accepted_final_scenario": int(last_status.get("accepted", "0")),
    "records_rejected_final_scenario": int(last_status.get("rejected", "0")),
    "replay_status_snapshots": pipeline_statuses,
    "fixed_memory_in_linker_ram": True,
    "static_ram_headroom_after_link_bytes": report["memory_limits_bytes"]["sram"] - report["firmware_image_bytes"]["linker_ram_region_used"],
})
# The live firmware keeps ECG and GPS as 7-second on-demand event staging
# buffers. Project a full 20-second history for those modalities from the
# schema's sample rates and record layout, without double-counting existing RAM.
ecg_extra = (int(250 * 20 + 1) - 1751) * (8 + 4 + 1)
gps_extra = (int(1 * 20 + 1) - 8) * (8 + 4 * (4 + 1))
full_history_extra = ecg_extra + gps_extra
projected_ram = report["firmware_image_bytes"]["linker_ram_region_used"] + full_history_extra
integrated["full_20s_all_modality_history_projection"] = {
    "schema_estimated_bytes": report["schema_circular_buffer"]["all_modalities_including_on_demand"]["total_bytes"],
    "current_sensor_ring_bytes": integrated["sensor_ring_bytes"],
    "additional_bytes_for_20s_ecg_and_gps": full_history_extra,
    "projected_linker_ram_bytes": projected_ram,
    "sram_limit_bytes": report["memory_limits_bytes"]["sram"],
    "fits_with_current_firmware_and_arena": projected_ram <= report["memory_limits_bytes"]["sram"],
    "bytes_over_limit": max(0, projected_ram - report["memory_limits_bytes"]["sram"]),
    "assumption": "Extend the current 7-second ECG (1751 records) and 8-record GPS staging rings to the schema's 20-second capacities (5001 and 21); all other current rings remain unchanged.",
}
event_lines = [line for line in log.splitlines() if "EVENT_RECORD " in line]
if event_lines:
    event = parse_fields(event_lines[0])
    integrated["event_record_example"] = {
        "event_id": event.get("id"),
        "trigger_reason": event.get("trigger_reason"),
        "trigger_timestamp_us": int(event["trigger_ts"]) if "trigger_ts" in event else None,
        "start_us": int(event["start"]) if "start" in event else None,
        "end_us": int(event["end"]) if "end" in event else None,
        "activity_class": int(event["activity_class"]) if event.get("activity_class", "255").isdigit() else None,
        "samples_accelerometer": int(event.get("samples_acc", "0")),
        "samples_gyroscope": int(event.get("samples_gyro", "0")),
        "retained_context_bytes": int(event.get("retained_bytes", "0")),
    }
stack_source = log + "\n" + robot_text
stack_lines = [line for line in stack_source.splitlines() if "MAIN_STACK " in line]
if stack_lines:
    stack = parse_fields(stack_lines[-1])
    report["execution_measurements"]["renode_stack"] = {
        "stack_bytes": int(stack["size"]),
        "minimum_unused_bytes": int(stack["minimum_unused"]),
        "estimated_peak_used_bytes": int(stack["estimated_peak_used"]),
        "method": "Zephyr k_thread_stack_space_get high-water sentinel during replay; Renode only",
    }
report["execution_measurements"]["renode_simulation_only"] = True
linker_ram = report["firmware_image_bytes"]["linker_ram_region_used"]
pipeline_ram = integrated["pipeline_object_bytes"]
arena_ram = report["tensor_arena"]["reserved_bytes"]
stack_ram = report["execution_measurements"].get("renode_stack", {}).get("stack_bytes", 0)
report["ram_budget"] = {
    "linker_ram_used_bytes": linker_ram,
    "sram_limit_bytes": report["memory_limits_bytes"]["sram"],
    "pipeline_object_bytes_included": pipeline_ram,
    "sensor_ring_bytes_included_in_pipeline": integrated["sensor_ring_bytes"],
    "event_context_bytes_included_in_pipeline": integrated["event_context_bytes"],
    "queue_descriptor_bytes_in_pipeline": integrated["queue_record_bytes"],
    "tflm_arena_reserved_bytes": arena_ram,
    "main_stack_configured_bytes": stack_ram,
    "main_stack_peak_used_bytes_renode": report["execution_measurements"].get("renode_stack", {}).get("estimated_peak_used_bytes"),
    "other_linker_ram_bytes": linker_ram - pipeline_ram - arena_ram - stack_ram,
    "remaining_sram_bytes": report["memory_limits_bytes"]["sram"] - linker_ram,
    "method": "Linker map total with runtime sizeof for Pipeline and TFLM arena; main stack size from Zephyr configuration. Sensor rings, context, and queue are components of Pipeline and are not added twice.",
}
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(f"TENSOR_ARENA_REPORT used={used_bytes} reserved={capacity_bytes} free={capacity_bytes - used_bytes}")
