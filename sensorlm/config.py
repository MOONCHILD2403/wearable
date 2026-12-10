from dataclasses import dataclass, field
from typing import List

@dataclass
class SensorLMConfig:
    """
    Configuration for SensorLM model architecture and data processing.
    Matches the multimodal sensor-language foundation model specs from Google Research.
    """
    # Sensor Input Config
    in_channels: int = 5            # [Accel_X, Accel_Y, Accel_Z, Heart_Rate, Skin_Temp]
    seq_len: int = 600              # 60 seconds at 10 Hz sampling rate
    patch_size: int = 10            # 10 timesteps per patch -> 60 sensor tokens per window
    sampling_rate: int = 10         # 10 Hz
    channel_names: List[str] = field(
        default_factory=lambda: ["Accel_X", "Accel_Y", "Accel_Z", "Heart_Rate", "Skin_Temp"]
    )
    
    # Encoder & Multimodal Embedding Config
    embed_dim: int = 256            # Shared latent space dimension
    encoder_layers: int = 3
    num_heads: int = 4
    
    # Decoder Language Config
    vocab_size: int = 1000          # Vocabulary size for sensor captioning domain
    max_text_len: int = 64          # Maximum generated output sentence length
    decoder_layers: int = 4
    decoder_heads: int = 4
    
    # Task Config
    num_activities: int = 5         # Default benchmark activities (Running, Walking, Resting, Sleeping, Workout)
    dropout: float = 0.1

    @property
    def num_patches(self) -> int:
        return self.seq_len // self.patch_size
