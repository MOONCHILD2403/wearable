"""
SensorLM: Learning the Language of Wearable Sensors
Minimal Standalone Inference Script

This script demonstrates inferencing with SensorLM:
1. Processing raw multi-channel wearable sensor stream (Accel X/Y/Z, Heart Rate, Skin Temp)
2. Performing Zero-Shot Activity Recognition via multimodal contrastive matching
3. Generating Natural Language Captions describing user physiological state and trends
"""

import sys
import os
import torch
import numpy as np

# Ensure UTF-8 output formatting for Windows terminals
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from sensorlm import SensorLM, SensorLMConfig, SensorDataGenerator

def main():
    print("=" * 70)
    print("      SensorLM: Learning the Language of Wearable Sensors")
    print("    Google Research (NeurIPS 2025) - PyTorch Inference Demo")
    print("=" * 70)
    
    # 1. Initialize SensorLM model and config
    config = SensorLMConfig(
        in_channels=5,
        seq_len=600,     # 60 seconds @ 10 Hz
        patch_size=10,   # 60 patch tokens per window
        embed_dim=256
    )
    
    print("\n[1] Initializing SensorLM Multimodal Model...")
    model = SensorLM(config)
    model.eval()
    print(f"    - Input Sensor Channels : {config.in_channels} ({', '.join(config.channel_names)})")
    print(f"    - Sampling Rate         : {config.sampling_rate} Hz (Sequence Length: {config.seq_len})")
    print(f"    - Patch Token Size      : {config.patch_size} ({config.num_patches} patch tokens)")
    print(f"    - Embedding Dimension   : {config.embed_dim}")

    # 2. Instantiate Sensor Generator & create test windows
    generator = SensorDataGenerator(config)
    
    activities_to_test = ["running", "walking", "resting", "sleeping", "workout"]
    
    for idx, act in enumerate(activities_to_test, 1):
        print("\n" + "-" * 70)
        print(f"TEST SAMPLE #{idx}: Simulated Sensor Stream for '{act.upper()}'")
        print("-" * 70)
        
        # Generate multi-channel signal (5, 600)
        raw_signal_np, ground_truth = generator.generate_sample(activity_type=act, seed=42 + idx)
        sensor_tensor = generator.to_tensor(raw_signal_np)
        
        # Print raw sensor metrics summary
        hr_mean = np.mean(raw_signal_np[3])
        hr_max = np.max(raw_signal_np[3])
        accel_mag = np.mean(np.sqrt(raw_signal_np[0]**2 + raw_signal_np[1]**2 + raw_signal_np[2]**2))
        temp_mean = np.mean(raw_signal_np[4])
        
        print("  | Sensor Window Statistics (60s Stream):")
        print(f"  |-- Heart Rate        : Mean {hr_mean:.1f} BPM | Max {hr_max:.1f} BPM")
        print(f"  |-- Accel Magnitude   : {accel_mag:.2f} g")
        print(f"  |-- Skin Temperature  : {temp_mean:.1f} °C")
        print(f"  +-- Ground Truth     : {ground_truth}")

        # 3. Perform Zero-Shot Activity Recognition
        print("\n  [A] SensorLM Zero-Shot Activity Classification:")
        candidate_prompts = [
            "The user is resting or sitting quietly",
            "The user is walking at a steady pace",
            "The user is running at high exertion intensity",
            "The user is sleeping in bed",
            "The user is performing a high-intensity workout session"
        ]
        
        predictions = model.predict_zero_shot(sensor_tensor, candidate_prompts)
        for prompt, score in list(predictions.items())[:3]:
            bar = "#" * int(score * 30)
            print(f"      {score*100:5.1f}% | {bar:<30} | {prompt}")

        # 4. Perform Natural Language Sensor Captioning
        print("\n  [B] SensorLM Generative Caption Output:")
        caption = model.generate_sensor_caption(sensor_tensor, raw_signal_np=raw_signal_np)
        print(f"      \"{caption}\"")

    print("\n" + "=" * 70)
    print("Inference completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
