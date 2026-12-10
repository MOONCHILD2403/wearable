import pandas as pd
import numpy as np
import torch
from typing import List, Tuple
from .config import SensorLMConfig

class CSVWearableDatasetLoader:
    """
    Helper to load real-world CSV sensor datasets (e.g., UCI HAR, WISDM, PAMAP2)
    and convert them into SensorLM tensor formats.
    """
    def __init__(self, config: SensorLMConfig = None):
        self.config = config or SensorLMConfig()

    def load_from_csv(
        self,
        csv_path: str,
        channel_columns: List[str],
        seq_len: int = 600
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Loads continuous CSV sensor data and extracts a window formatted for SensorLM.
        
        Args:
            csv_path: Absolute or relative path to CSV file
            channel_columns: List of column names matching [Accel_X, Accel_Y, Accel_Z, Heart_Rate, Skin_Temp]
            seq_len: Target sequence length (default 600 timesteps)
        Returns:
            sensor_tensor: PyTorch tensor of shape (1, 5, seq_len)
            raw_signal_np: Numpy array of shape (5, seq_len)
        """
        df = pd.read_csv(csv_path)
        
        # Extract requested columns
        extracted = []
        for col in channel_columns:
            if col in df.columns:
                extracted.append(df[col].values)
            else:
                # If optional channel missing, pad with default resting baseline
                if "hr" in col.lower() or "heart" in col.lower():
                    extracted.append(np.full(len(df), 70.0))
                elif "temp" in col.lower():
                    extracted.append(np.full(len(df), 33.5))
                else:
                    extracted.append(np.full(len(df), 0.0))
                    
        signal_np = np.stack(extracted, axis=0) # (5, N)
        
        # Slice or pad to seq_len
        if signal_np.shape[1] >= seq_len:
            signal_np = signal_np[:, :seq_len]
        else:
            pad_width = seq_len - signal_np.shape[1]
            signal_np = np.pad(signal_np, ((0, 0), (0, pad_width)), mode='edge')
            
        tensor = torch.tensor(signal_np, dtype=torch.float32).unsqueeze(0)
        return tensor, signal_np
