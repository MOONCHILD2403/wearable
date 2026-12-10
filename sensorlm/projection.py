import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import SensorLMConfig

class CrossModalProjection(nn.Module):
    """
    Projects sensor representations and text prompt representations into a 
    joint multimodal embedding space for alignment, contrastive matching, 
    and language decoder conditioning.
    """
    def __init__(self, config: SensorLMConfig):
        super().__init__()
        self.config = config
        
        # Sensor projection MLP
        self.sensor_proj = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim),
            nn.GELU(),
            nn.Linear(config.embed_dim, config.embed_dim)
        )
        
        # Text query projection MLP
        self.text_proj = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim),
            nn.GELU(),
            nn.Linear(config.embed_dim, config.embed_dim)
        )
        
        # Learnable logit scale factor (temperature parameter)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1.0 / 0.07)))

    def project_sensor(self, sensor_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sensor_features: (B, num_tokens, embed_dim) or (B, embed_dim)
        Returns:
            projected normalized features
        """
        proj = self.sensor_proj(sensor_features)
        return F.normalize(proj, p=2, dim=-1)

    def project_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            text_features: (B, embed_dim) or (Num_Classes, embed_dim)
        Returns:
            projected normalized text features
        """
        proj = self.text_proj(text_features)
        return F.normalize(proj, p=2, dim=-1)

    def compute_similarity(self, sensor_embeds: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        """
        Computes cosine similarity logits between sensor global tokens and text candidate embeddings.
        Args:
            sensor_embeds: (B, embed_dim) - normalized
            text_embeds: (Num_Classes, embed_dim) - normalized
        Returns:
            logits: (B, Num_Classes)
        """
        scale = self.logit_scale.exp()
        logits = scale * torch.matmul(sensor_embeds, text_embeds.t())
        return logits
