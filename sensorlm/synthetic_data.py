import numpy as np
import torch
from typing import Dict, Tuple, List
from .config import SensorLMConfig

class SensorDataGenerator:
    """
    Simulates realistic multi-channel continuous wearable sensor streams (Fitbit / Pixel Watch format).
    Channels generated (10 Hz sampling rate, 60-second window = 600 timesteps):
      0: Accel_X (g)
      1: Accel_Y (g)
      2: Accel_Z (g)
      3: Heart Rate (BPM)
      4: Skin Temperature (°C)
    """
    def __init__(self, config: SensorLMConfig = None):
        self.config = config or SensorLMConfig()
        
    def generate_sample(self, activity_type: str = "running", seed: int = None) -> Tuple[np.ndarray, str]:
        """
        Generates realistic 5-channel continuous sensor window for a specific activity.
        
        Args:
            activity_type: One of ["running", "walking", "resting", "sleeping", "workout"]
            seed: Random seed for reproducible generation
        Returns:
            signal: numpy array of shape (5, seq_len)
            ground_truth_label: Activity label text
        """
        if seed is not None:
            np.random.seed(seed)
            
        t = np.linspace(0, 60, self.config.seq_len) # 60 seconds
        
        activity = activity_type.lower()
        if activity == "running":
            # High frequency periodic acceleration + high HR + elevated temp
            stride_freq = 2.8 # ~168 strides per minute
            accel_x = 0.8 * np.sin(2 * np.pi * stride_freq * t) + np.random.normal(0, 0.2, len(t))
            accel_y = 1.2 * np.cos(2 * np.pi * stride_freq * t) + np.random.normal(0, 0.25, len(t)) + 0.98
            accel_z = 0.5 * np.sin(4 * np.pi * stride_freq * t) + np.random.normal(0, 0.15, len(t))
            
            # HR ramping up from 135 to 165
            hr = np.linspace(135, 162, len(t)) + np.random.normal(0, 1.5, len(t))
            temp = 34.2 + 0.01 * t + np.random.normal(0, 0.05, len(t))
            label = "High-intensity Running / Sprinting"

        elif activity == "walking":
            # Moderate periodic movement (~110 steps/min) + moderate HR
            step_freq = 1.8
            accel_x = 0.3 * np.sin(2 * np.pi * step_freq * t) + np.random.normal(0, 0.08, len(t))
            accel_y = 0.4 * np.cos(2 * np.pi * step_freq * t) + np.random.normal(0, 0.1, len(t)) + 0.98
            accel_z = 0.2 * np.sin(2 * np.pi * step_freq * t) + np.random.normal(0, 0.05, len(t))
            
            hr = 92.0 + 2.0 * np.sin(0.1 * t) + np.random.normal(0, 1.0, len(t))
            temp = 33.5 + np.random.normal(0, 0.03, len(t))
            label = "Moderate Pace Walking"

        elif activity == "sleeping":
            # Minimal motion + low HR + steady temp
            accel_x = np.random.normal(0, 0.02, len(t))
            accel_y = 0.98 + np.random.normal(0, 0.02, len(t))
            accel_z = np.random.normal(0, 0.02, len(t))
            
            hr = 54.0 + 1.5 * np.sin(0.05 * t) + np.random.normal(0, 0.5, len(t))
            temp = 35.8 + np.random.normal(0, 0.02, len(t))
            label = "Deep Sleep / Recovery"

        elif activity == "workout":
            # Bursts of motion + high HR + variable accel
            burst = np.sin(2 * np.pi * 0.5 * t)
            accel_x = 0.9 * burst * np.sin(2 * np.pi * 3.0 * t) + np.random.normal(0, 0.15, len(t))
            accel_y = 1.0 + 0.7 * burst + np.random.normal(0, 0.2, len(t))
            accel_z = 0.6 * np.cos(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.1, len(t))
            
            hr = 145.0 + 10.0 * np.sin(0.08 * t) + np.random.normal(0, 2.0, len(t))
            temp = 34.5 + np.random.normal(0, 0.05, len(t))
            label = "Vigorous Gym Workout / Interval Training"

        else: # resting / sitting
            # Static postural gravity on Y axis + resting HR (~68 bpm)
            accel_x = np.random.normal(0, 0.03, len(t))
            accel_y = 0.98 + np.random.normal(0, 0.03, len(t))
            accel_z = np.random.normal(0, 0.03, len(t))
            
            hr = 68.0 + 2.0 * np.cos(0.15 * t) + np.random.normal(0, 0.8, len(t))
            temp = 33.2 + np.random.normal(0, 0.03, len(t))
            label = "Sedentary Resting / Desk Work"

        signal = np.stack([accel_x, accel_y, accel_z, hr, temp], axis=0) # (5, 600)
        return signal.astype(np.float32), label

    def to_tensor(self, signal_np: np.ndarray) -> torch.Tensor:
        """
        Converts (5, 600) signal array to PyTorch batch tensor (1, 5, 600).
        """
        return torch.tensor(signal_np, dtype=torch.float32).unsqueeze(0)
