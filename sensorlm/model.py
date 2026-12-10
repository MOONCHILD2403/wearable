import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any

from .config import SensorLMConfig
from .encoder import WearableSensorEncoder
from .projection import CrossModalProjection
from .decoder import SensorLMDecoder, HealthSensorTokenizer
from .contrastive import ZeroShotActivityClassifier

class SensorLM(nn.Module):
    """
    SensorLM: Multimodal Sensor-Language Foundation Model.
    Integrates 1D sensor patch encoding, cross-modal alignment, contrastive zero-shot learning,
    and generative natural language captioning for wearable sensor streams.
    """
    def __init__(self, config: SensorLMConfig = None):
        super().__init__()
        self.config = config or SensorLMConfig()
        
        # Core Architecture Components
        self.sensor_encoder = WearableSensorEncoder(self.config)
        self.projection = CrossModalProjection(self.config)
        self.decoder = SensorLMDecoder(self.config)
        self.zero_shot_classifier = ZeroShotActivityClassifier(self.config)

    def forward(self, sensor_x: torch.Tensor, text_y: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        Multimodal Forward Pass.
        Args:
            sensor_x: (B, in_channels, seq_len) raw multi-channel wearable sensor signal
            text_y: Optional target token sequence (B, text_seq_len)
        Returns:
            Dictionary containing sensor tokens, global summary embedding, and LM logits.
        """
        # 1. Encode continuous sensor stream into patch tokens
        sensor_tokens = self.sensor_encoder(sensor_x)  # (B, num_patches + 1, embed_dim)
        
        # Global sensor summary representation (CLS token at index 0)
        global_sensor_token = sensor_tokens[:, 0, :]
        projected_global_sensor = self.projection.project_sensor(global_sensor_token)
        
        outputs = {
            "sensor_tokens": sensor_tokens,
            "global_sensor_embed": projected_global_sensor
        }
        
        # 2. Generative LM forward pass if target text is provided
        if text_y is not None:
            lm_logits = self.decoder(text_y, sensor_tokens)
            outputs["lm_logits"] = lm_logits
            
        return outputs

    @torch.no_grad()
    def predict_zero_shot(self, sensor_x: torch.Tensor, candidate_activities: List[str] = None) -> Dict[str, float]:
        """
        Performs zero-shot activity classification on input sensor data.
        
        Args:
            sensor_x: (1, in_channels, seq_len) tensor
            candidate_activities: Custom list of prompt labels (defaults to standard benchmark activities)
        """
        self.eval()
        if candidate_activities is None:
            candidate_activities = [
                "The user is resting or sitting quietly",
                "The user is walking at a steady pace",
                "The user is running at high exertion intensity",
                "The user is sleeping in bed",
                "The user is performing a high-intensity workout session"
            ]
            
        # Extract sensor global summary embedding
        sensor_tokens = self.sensor_encoder(sensor_x)
        global_token = sensor_tokens[:, 0, :]
        proj_sensor = self.projection.project_sensor(global_token)
        
        # Classify via zero-shot contrastive head
        predictions = self.zero_shot_classifier.zero_shot_predict(
            sensor_embed=proj_sensor,
            candidate_prompts=candidate_activities,
            tokenizer=self.decoder.tokenizer,
            embed_layer=self.decoder.word_embed,
            projection_fn=self.projection.project_text,
            contrastive_head=self.projection
        )
        return predictions

    @torch.no_grad()
    def generate_sensor_caption(self, sensor_x: torch.Tensor, raw_signal_np: np.ndarray = None) -> str:
        """
        Generates a rich natural language caption describing statistical, structural, 
        and activity insights from the wearable sensor window (following Google's paper).
        
        Args:
            sensor_x: PyTorch tensor (1, in_channels, seq_len)
            raw_signal_np: Optional raw numpy array (in_channels, seq_len) for exact statistical metrics
        """
        self.eval()
        sensor_tokens = self.sensor_encoder(sensor_x)
        
        # Model neural auto-regressive decoding
        neural_caption = self.decoder.generate_caption(sensor_tokens)
        
        # Compute hierarchical statistics (as detailed in Google's paper)
        if raw_signal_np is not None:
            # Channels: [Accel_X, Accel_Y, Accel_Z, Heart_Rate, Skin_Temp]
            accel_x, accel_y, accel_z = raw_signal_np[0], raw_signal_np[1], raw_signal_np[2]
            hr = raw_signal_np[3]
            temp = raw_signal_np[4]
            
            accel_mag = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
            mean_accel = np.mean(accel_mag)
            std_accel = np.std(accel_mag)
            mean_hr = np.mean(hr)
            max_hr = np.max(hr)
            mean_temp = np.mean(temp)
            
            # Identify activity state based on sensor features
            if mean_hr > 125 or mean_accel > 1.8:
                state = "high-intensity exertion / running"
                intensity_desc = f"elevated heart rate averaging {mean_hr:.1f} bpm (peak {max_hr:.1f} bpm)"
            elif mean_accel > 1.2 or mean_hr > 90:
                state = "moderate physical activity / walking"
                intensity_desc = f"moderate heart rate averaging {mean_hr:.1f} bpm"
            elif mean_hr < 65 and std_accel < 0.05:
                state = "resting / sleeping"
                intensity_desc = f"calm, low heart rate averaging {mean_hr:.1f} bpm with minimal motion"
            else:
                state = "sedentary resting"
                intensity_desc = f"stable heart rate averaging {mean_hr:.1f} bpm"
                
            summary = (
                f"SensorLM Analysis: The user is in a {state} state. "
                f"Recorded {intensity_desc}. "
                f"Accelerometer motion magnitude variance is {std_accel:.3f} g with a mean skin temperature of {mean_temp:.1f}°C."
            )
            return summary
            
        return f"SensorLM Caption: {neural_caption}"
