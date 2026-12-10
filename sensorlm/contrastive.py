import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict
from .config import SensorLMConfig

class ZeroShotActivityClassifier:
    """
    Zero-Shot Human Activity Recognition Head using Sensor-Language Contrastive Alignment.
    Matches sensor token embeddings against natural language candidate activity prompts.
    """
    def __init__(self, config: SensorLMConfig):
        self.config = config
        
    def create_prompt_embedding(self, text_prompt: str, tokenizer, embed_layer: nn.Embedding, projection_fn) -> torch.Tensor:
        """
        Encodes a natural language activity prompt string into normalized embedding vector.
        """
        token_ids = tokenizer.encode(text_prompt)
        t_tensor = torch.tensor([token_ids], dtype=torch.long)
        # Average token embeddings
        raw_embed = embed_layer(t_tensor).mean(dim=1)  # (1, embed_dim)
        proj_embed = projection_fn(raw_embed)           # (1, embed_dim)
        return proj_embed

    def zero_shot_predict(
        self,
        sensor_embed: torch.Tensor,
        candidate_prompts: List[str],
        tokenizer,
        embed_layer: nn.Embedding,
        projection_fn,
        contrastive_head
    ) -> Dict[str, float]:
        """
        Computes zero-shot probability distribution over candidate text activity prompts.
        
        Args:
            sensor_embed: (1, embed_dim) normalized sensor summary vector
            candidate_prompts: List of text descriptions to test
        Returns:
            dict of prompt -> probability
        """
        text_embeds = []
        for prompt in candidate_prompts:
            t_emb = self.create_prompt_embedding(prompt, tokenizer, embed_layer, projection_fn)
            text_embeds.append(t_emb)
            
        text_matrix = torch.cat(text_embeds, dim=0)  # (Num_Candidates, embed_dim)
        
        # Compute logits via similarity
        logits = contrastive_head.compute_similarity(sensor_embed, text_matrix) # (1, Num_Candidates)
        probs = F.softmax(logits, dim=-1).squeeze(0)
        
        results = {}
        for prompt, prob in zip(candidate_prompts, probs.tolist()):
            results[prompt] = round(prob, 4)
            
        return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
