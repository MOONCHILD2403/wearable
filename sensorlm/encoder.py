import torch
import torch.nn as nn
import math
from .config import SensorLMConfig

class WearableSensorEncoder(nn.Module):
    """
    1D Convolutional Patch Encoder for Multimodal Wearable Sensors.
    Converts raw multi-channel time series (Accel, HR, Temp) into token embeddings.
    """
    def __init__(self, config: SensorLMConfig):
        super().__init__()
        self.config = config
        
        # 1D Patch Conv Projection: (B, in_channels, seq_len) -> (B, embed_dim, num_patches)
        self.patch_proj = nn.Conv1d(
            in_channels=config.in_channels,
            out_channels=config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size
        )
        
        # Temporal Positional Embeddings
        self.pos_embed = nn.Parameter(
            torch.zeros(1, config.num_patches, config.embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.layer_norm = nn.LayerNorm(config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer Encoder Blocks for temporal dynamics modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.embed_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.encoder_layers
        )
        
        # Sensor Summary Token [CLS-like token]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, in_channels, seq_len)
        Returns:
            sensor_tokens: Tensor of shape (B, num_patches + 1, embed_dim)
                           First token is global summary representation.
        """
        B, C, L = x.shape
        # Patch projection
        # (B, C, L) -> (B, embed_dim, num_patches)
        x_patches = self.patch_proj(x)
        # Transpose to (B, num_patches, embed_dim)
        x_patches = x_patches.transpose(1, 2)
        
        # Add positional encoding
        x_patches = x_patches + self.pos_embed
        
        # Prepend global summary [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_tokens = torch.cat((cls_tokens, x_patches), dim=1)
        
        x_tokens = self.layer_norm(x_tokens)
        x_tokens = self.dropout(x_tokens)
        
        # Pass through Transformer encoder
        output_tokens = self.transformer(x_tokens)
        return output_tokens
