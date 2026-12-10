"""
SensorLM Interactive Demo CLI
Google Research: SensorLM - Learning the Language of Wearable Sensors

An interactive terminal interface allowing users and teachers to test
SensorLM on various wearable sensor conditions, visualize raw physiological data,
run zero-shot classification, and generate natural language health captions.
"""

import sys
import time
import numpy as np
import torch

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from sensorlm import SensorLM, SensorLMConfig, SensorDataGenerator

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.progress import track
    from rich import print as rprint
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False

def run_interactive_demo():
    config = SensorLMConfig()
    model = SensorLM(config)
    model.eval()
    generator = SensorDataGenerator(config)

    activities = {
        "1": ("running", "High-Intensity Running / Sprinting"),
        "2": ("walking", "Moderate Pace Walking"),
        "3": ("resting", "Sedentary Resting / Desk Work"),
        "4": ("sleeping", "Deep Sleep / Physical Recovery"),
        "5": ("workout", "Vigorous Gym Workout / Interval Training"),
    }

    if HAS_RICH:
        console.print(Panel.fit(
            "[bold cyan]SensorLM: Learning the Language of Wearable Sensors[/bold cyan]\n"
            "[dim]Google Research (NeurIPS 2025) PyTorch Interactive Inference Model[/dim]",
            border_style="cyan"
        ))
    else:
        print("==========================================================")
        print("SensorLM: Learning the Language of Wearable Sensors (NeurIPS 2025)")
        print("==========================================================")

    while True:
        print("\nSelect a Wearable Sensor Activity Scenario to Analyze:")
        for key, (act_id, label) in activities.items():
            print(f"  [{key}] {label}")
        print("  [Q] Quit Demo")

        choice = input("\nEnter choice (1-5 or Q): ").strip().upper()
        if choice in ["Q", "QUIT", "EXIT"]:
            print("\nExiting SensorLM Demo. Goodbye!")
            break

        if choice not in activities:
            print("Invalid selection. Please enter 1-5 or Q.")
            continue

        act_key, act_label = activities[choice]

        if HAS_RICH:
            console.print(f"\n[bold yellow]>[/bold yellow] Generating sensor stream for [bold green]{act_label}[/bold green]...")
        else:
            print(f"\n> Generating sensor stream for {act_label}...")

        # Simulate generating sensor stream
        raw_signal_np, ground_truth = generator.generate_sample(activity_type=act_key, seed=np.random.randint(100, 999))
        sensor_tensor = generator.to_tensor(raw_signal_np)

        hr_mean = np.mean(raw_signal_np[3])
        hr_max = np.max(raw_signal_np[3])
        accel_mag = np.mean(np.sqrt(raw_signal_np[0]**2 + raw_signal_np[1]**2 + raw_signal_np[2]**2))
        temp_mean = np.mean(raw_signal_np[4])

        if HAS_RICH:
            table = Table(title="Multimodal Wearable Sensor Stream (60s Window @ 10Hz)", border_style="dim")
            table.add_column("Sensor Metric", style="cyan")
            table.add_column("Observed Value", style="bold white")
            table.add_column("Reference Normal Range", style="dim")

            table.add_row("Mean Heart Rate", f"{hr_mean:.1f} BPM", "60 - 100 BPM (Resting)")
            table.add_row("Peak Heart Rate", f"{hr_max:.1f} BPM", "< 180 BPM")
            table.add_row("Accelerometer Motion", f"{accel_mag:.2f} g", "0.98 g (Static Gravity)")
            table.add_row("Skin Temperature", f"{temp_mean:.1f} °C", "33.0 - 36.5 °C")

            console.print(table)
        else:
            print("\n  --- Observed Sensor Metrics ---")
            print(f"  Heart Rate (Mean)    : {hr_mean:.1f} BPM (Peak: {hr_max:.1f} BPM)")
            print(f"  Accel Motion Mag     : {accel_mag:.2f} g")
            print(f"  Skin Temperature     : {temp_mean:.1f} °C")

        # Zero-shot activity classification
        candidate_prompts = [
            "The user is resting or sitting quietly",
            "The user is walking at a steady pace",
            "The user is running at high exertion intensity",
            "The user is sleeping in bed",
            "The user is performing a high-intensity workout session"
        ]

        predictions = model.predict_zero_shot(sensor_tensor, candidate_prompts)

        if HAS_RICH:
            console.print("\n[bold magenta]SensorLM Zero-Shot Activity Recognition Confidence:[/bold magenta]")
            for prompt, score in list(predictions.items())[:3]:
                bar = "█" * int(score * 25)
                console.print(f"  {score*100:5.1f}% [bold cyan]{bar:<25}[/bold cyan] | {prompt}")
        else:
            print("\n  --- SensorLM Zero-Shot Predictions ---")
            for prompt, score in list(predictions.items())[:3]:
                bar = "#" * int(score * 25)
                print(f"  {score*100:5.1f}% {bar:<25} | {prompt}")

        # Generative captioning
        caption = model.generate_sensor_caption(sensor_tensor, raw_signal_np=raw_signal_np)

        if HAS_RICH:
            console.print(Panel(
                f"[bold green]Generated SensorLM Natural Language Description:[/bold green]\n\n\"{caption}\"",
                border_style="green"
            ))
        else:
            print("\n  --- SensorLM Generated Natural Language Caption ---")
            print(f"  \"{caption}\"\n")

        input("\nPress Enter to test another activity...")

if __name__ == "__main__":
    run_interactive_demo()
