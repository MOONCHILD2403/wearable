"""Summarize multitask firmware size, arena, stack, and Renode parity results."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "virtual-watch" / "firmware_multitask" / "build"
ARTIFACTS = ROOT / "phase-a" / "artifacts"


def run():
    build_log = (BUILD / "zephyr-build.log").read_text(encoding="utf-8", errors="replace")
    uart = (BUILD / "uart_output.txt").read_text(encoding="utf-8", errors="replace")
    config = (BUILD / "zephyr" / ".config").read_text(encoding="utf-8", errors="replace")
    quant = json.loads((ARTIFACTS / "slip_multitask_quantization_report.json").read_text(encoding="utf-8"))
    vectors = json.loads((ARTIFACTS / "slip_multitask_firmware_vectors.json").read_text(encoding="utf-8"))

    flash = re.search(r"FLASH:\s+(\d+) B", build_log)
    ram = re.search(r"RAM:\s+(\d+) B", build_log)
    arena = re.search(r"TENSOR_ARENA used_bytes=(\d+) capacity_bytes=(\d+)", uart)
    stack = re.search(r"MAIN_STACK configured=(\d+) minimum_unused=(\d+) peak_used=(\d+)", uart)
    summary = re.search(
        r"VECTOR_SUMMARY count=(\d+) all_head_exact=(\d+) task_head_exact=(\d+) prediction=(\d+) "
        r"exact_mismatch_mask=(0x[0-9a-f]+) prediction_mismatch_mask=(0x[0-9a-f]+) "
        r"max_hr_delta=(\d+) ticks_min=(\d+) ticks_mean=(\d+) ticks_max=(\d+)", uart
    )
    clock = re.search(r"CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC=(\d+)", config)
    if not all((flash, ram, arena, stack, summary, clock)):
        raise RuntimeError("Could not parse complete firmware build and UART profiling results")

    count, all_exact, task_exact, pred, exact_mask, pred_mask, max_hr, min_ticks, mean_ticks, max_ticks = summary.groups()
    vector_count = int(count)
    clock_hz = int(clock.group(1))
    report = {
        "target": "nRF52840 / Cortex-M4F; Zephyr pinned by virtual-watch/dependencies.lock.yml",
        "build_status": (BUILD / "zephyr" / "zephyr.elf").exists() and (BUILD / "zephyr" / "zephyr.hex").exists(),
        "flash_limit_bytes": 1_048_576,
        "sram_limit_bytes": 262_144,
        "firmware_flash_bytes": int(flash.group(1)),
        "firmware_sram_bytes": int(ram.group(1)),
        "fits_flash": int(flash.group(1)) <= 1_048_576,
        "fits_sram": int(ram.group(1)) <= 262_144,
        "elf_file_bytes": (BUILD / "zephyr" / "zephyr.elf").stat().st_size,
        "hex_file_bytes": (BUILD / "zephyr" / "zephyr.hex").stat().st_size,
        "model_file_bytes": quant["model_size_bytes"],
        "model_parameter_count_deployed": quant["deployed_parameter_count_including_heads"],
        "macs_per_window": quant["macs_per_window"],
        "operators": sorted(set(quant["operators"])),
        "operator_coverage_float_operators": quant["float_operators"],
        "cmsis_nn_kernels_enabled_in_zephyr": "CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y" in config,
        "tensor_quantization_validated_by_firmware": "quantization=validated" in uart,
        "tensor_arena": {"used_bytes_renode": int(arena.group(1)), "reserved_bytes": int(arena.group(2))},
        "stack_renode": {"configured_bytes": int(stack.group(1)), "minimum_unused_bytes": int(stack.group(2)),
                         "peak_used_bytes": int(stack.group(3))},
        "heldout_vectors": {
            "count": vector_count,
            "source_split": "test participants only",
            "all_head_exact_output_match_count": int(all_exact),
            "relevant_task_output_exact_match_count": int(task_exact),
            "task_prediction_or_hr_tolerance_match_count": int(pred),
            "prediction_agreement_fraction": int(pred) / vector_count,
            "exact_output_mismatch_mask_hex": exact_mask,
            "task_prediction_mismatch_mask_hex": pred_mask,
            "max_heart_rate_quantized_output_delta_lsb": int(max_hr),
            "task_class_coverage": vectors["task_class_coverage"],
            "known_mismatch": "UCI HAR vector 3: Python has tied top logits (class 0 and 2, value 7); Renode TFLM yields class 2 one LSB above class 0, so argmax IDs differ.",
        },
        "renode_timing": {
            "configured_cycle_counter_hz": clock_hz,
            "invoke_ticks_min_mean_max": [int(min_ticks), int(mean_ticks), int(max_ticks)],
            "mean_invoke_ms_as_configured": 1000.0 * int(mean_ticks) / clock_hz,
            "scope": "Renode simulated timing from k_cycle_get_32; not physical MCU latency",
        },
        "physical_board_latency_or_energy": None,
        "renode_uart_capture": str(BUILD / "uart_output.txt"),
    }
    report["deployment_build_memory_status"] = bool(report["build_status"] and report["fits_flash"] and report["fits_sram"] and arena)
    out = ARTIFACTS / "slip_multitask_firmware_validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
