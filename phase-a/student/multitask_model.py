"""Small shared wearable encoder for activity, sleep, HR and SLIP KD."""

from __future__ import annotations

import torch
from torch import nn


class MultitaskWearableStudent(nn.Module):
    """Ten canonical sensor channels plus ten explicit validity channels."""

    def __init__(self, activity_classes: dict[str, int], sleep_classes: int = 5,
                 channels: int = 10, embedding_dim: int = 640):
        super().__init__()
        self.channels = channels
        self.encoder = nn.Sequential(
            nn.Conv1d(channels * 2, 48, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2, groups=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(96, 128), nn.GELU(),
        )
        self.activity_heads = nn.ModuleDict({k: nn.Linear(128, v) for k, v in activity_classes.items()})
        self.sleep_head = nn.Linear(128, sleep_classes)
        self.hr_head = nn.Linear(128, 1)
        self.embedding_projection = nn.Linear(128, embedding_dim)

    def forward(self, signal: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        if signal.ndim != 3 or signal.shape[1] != self.channels:
            raise ValueError(f"signal must be [B,{self.channels},T], got {tuple(signal.shape)}")
        if valid.shape != signal.shape:
            raise ValueError("validity mask shape must match signal")
        x = torch.cat((signal * valid, valid.to(signal.dtype)), dim=1)
        features = self.encoder(x)
        return {
            "activity": {name: head(features) for name, head in self.activity_heads.items()},
            "sleep": self.sleep_head(features),
            "heart_rate": self.hr_head(features).squeeze(-1),
            "projection": self.embedding_projection(features),
        }


def model_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
