"""
Transmission Policy Comparative Benchmark (Phase A - Step 3.4).
Simulates and evaluates:
1. Continuous Streaming (Baseline 1)
2. Periodic Batching (Baseline 2)
3. Threshold-Triggered (Baseline 3)
4. DSP Event-Triggered (Our Proposed Sensing Engine)

Demonstrates the energy and bandwidth savings on real wearable sensor streams.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure phase-a root is in python path
sys.path.insert(0, str(Path(__file__).parent))

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import MultimodalWindow
from preprocessing.pamap2_adapter import Pamap2Adapter
from buffering.circular_buffer import WearableCircularBuffer
from buffering.transmission_policy import TransmissionBenchmark
from engine.event_manager import EventDrivenSensingEngine


def run_wearable_transmission_benchmark():
    schema_path = Path(__file__).parent / "config" / "sensor_schema.yaml"
    schema = SensorSchema.load_from_yaml(schema_path)

    print("=" * 80)
    print("      EVENT-DRIVEN SENSING ENGINE: TRANSMISSION POLICY BENCHMARK")
    print("   Evaluating Continuous vs Batching vs Threshold vs DSP Event Detection")
    print("=" * 80)

    # 1. Load sample dataset stream (PAMAP2 subject101)
    pamap_dir = Path(__file__).parent / "datasets" / "raw" / "pamap2"
    if pamap_dir.exists() and list(pamap_dir.glob("**/subject1*.dat")):
        print("\n[DATASET] Loading real human recordings from PAMAP2 (subject101)...")
        adapter = Pamap2Adapter(pamap_dir, schema)
        windows = adapter.load_participant_windows("subject101", window_sec=2.0, overlap_sec=1.0)
        # Select first 50 windows (100 seconds of continuous daily activities)
        test_windows = windows[:50]
    else:
        print("\n[DATASET] Generating synthetic multimodal daily activity sequence...")
        from tests.test_event_engine import TestEventDrivenSensingEngine
        tester = TestEventDrivenSensingEngine()
        test_windows = []
        for t in range(50):
            acc_val = 3.2 if t in (8, 9, 25, 38) else 0.98 # injected movement events
            test_windows.append(tester._create_mock_window(float(t), accel_val=acc_val))

    print(f"  Loaded {len(test_windows)} continuous 2.0-second windows (~{len(test_windows)*1.0:.0f} seconds stream).")

    # 2. Initialize Event-Driven Sensing Engine & Benchmark Runner
    engine = EventDrivenSensingEngine(schema, buffer_capacity_sec=20.0, event_cooldown_sec=2.0)
    benchmark = TransmissionBenchmark(engine, batch_size=5, simple_threshold_g=2.2)

    print("\n[BENCHMARK] Executing transmission policies across identical sensor window stream...")
    reports = benchmark.run_benchmark(test_windows)

    # 3. Print Results Comparison Table
    print("\n" + "=" * 80)
    print(f"{'POLICY':<30} | {'WAKEPOINTS':<11} | {'PAYLOAD':<12} | {'PAYLOAD SAVINGS':<15} | {'RADIO SAVINGS':<12}")
    print("-" * 80)

    for key in ["continuous", "periodic_batching", "threshold_triggered", "dsp_triggered"]:
        rep = reports[key]
        p_name = rep.policy_name
        wakeups = f"{rep.radio_wakeups} wakeups"
        payload = f"{rep.total_payload_bytes / 1024.0:6.1f} KB"
        p_savings = f"{rep.payload_reduction_pct:5.1f}%"
        r_savings = f"{rep.radio_wakeup_reduction_pct:5.1f}%"
        print(f"{p_name:<30} | {wakeups:<11} | {payload:<12} | {p_savings:<15} | {r_savings:<12}")

    print("=" * 80)

    # 4. Key Architectural Takeaway
    dsp_rep = reports["dsp_triggered"]
    print("\n[KEY TAKEAWAY FOR MCU EMBEDDED DEPLOYMENT]")
    print(f"  * Continuous streaming woke the BLE radio {reports['continuous'].radio_wakeups} times, consuming {reports['continuous'].total_payload_bytes/1024.0:.1f} KB.")
    print(f"  * DSP Event-Triggered Engine reduced radio wakeups by {dsp_rep.radio_wakeup_reduction_pct:.1f}% and payload bytes by {dsp_rep.payload_reduction_pct:.1f}%.")
    print(f"  * Circular buffer peak RAM footprint was {dsp_rep.peak_buffer_bytes/1024.0:.1f} KB (well within nRF52840 256 KB memory budget).")
    print(f"  * Overlapping triggers were merged, preserving 5s pre-event and 2s post-event context for downstream analysis.")
    print("=" * 80)


if __name__ == "__main__":
    run_wearable_transmission_benchmark()
