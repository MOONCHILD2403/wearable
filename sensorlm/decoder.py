import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict
from .config import SensorLMConfig

class HealthSensorTokenizer:
    """
    Specialized domain vocabulary & tokenizer for wearable sensor captions and queries.
    Provides bidirectional mapping between text strings and token IDs.
    """
    DEFAULT_VOCAB = [
        "<pad>", "<bos>", "<eos>", "<unk>",
        "The", "user", "is", "currently", "engaging", "in", "resting", "walking",
        "running", "sleeping", "high-intensity", "workout", "cycling", "swimming",
        "with", "an", "average", "heart", "rate", "of", "elevated", "normal",
        "low", "bpm", "and", "accelerometer", "motion", "intensity", "level",
        "skin", "temperature", "is", "steady", "slightly", "increased", "decreased",
        "deep", "light", "REM", "sleep", "stage", "calm", "vigorous", "physical",
        "activity", "recovery", "state", "detected", "period", "overall",
        "cardiovascular", "strain", "moderate", "exertion", "session", "."
    ]

    def __init__(self):
        self.vocab = list(self.DEFAULT_VOCAB)
        # Fill up to 1000 tokens for embedding compatibility
        while len(self.vocab) < 1000:
            self.vocab.append(f"<extra_id_{len(self.vocab)}>")
            
        self.word2id = {w: i for i, w in enumerate(self.vocab)}
        self.id2word = {i: w for i, w in enumerate(self.vocab)}
        
        self.pad_id = self.word2id["<pad>"]
        self.bos_id = self.word2id["<bos>"]
        self.eos_id = self.word2id["<eos>"]
        self.unk_id = self.word2id["<unk>"]

    def encode(self, text: str) -> List[int]:
        tokens = text.replace(".", " .").split()
        return [self.word2id.get(w, self.unk_id) for w in tokens]

    def decode(self, token_ids: List[int]) -> str:
        words = []
        for tid in token_ids:
            if tid in (self.pad_id, self.bos_id, self.eos_id):
                continue
            words.append(self.id2word.get(tid, "<unk>"))
        res = " ".join(words)
        return res.replace(" .", ".")

class SensorLMDecoder(nn.Module):
    """
    Auto-regressive Causal Transformer Language Decoder.
    Conditioned on prefix sensor token embeddings from WearableSensorEncoder.
    """
    def __init__(self, config: SensorLMConfig):
        super().__init__()
        self.config = config
        self.tokenizer = HealthSensorTokenizer()
        
        # Word Token Embeddings
        self.word_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, config.max_text_len, config.embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Transformer Decoder Layer with Cross-Attention over Sensor Tokens
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.embed_dim,
            nhead=config.decoder_heads,
            dim_feedforward=config.embed_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.decoder_layers
        )
        
        # Output vocabulary projection head
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(self, text_token_ids: torch.Tensor, sensor_prefix_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            text_token_ids: (B, seq_len) target text token IDs
            sensor_prefix_tokens: (B, num_sensor_tokens, embed_dim) encoder output
        Returns:
            logits: (B, seq_len, vocab_size)
        """
        B, T = text_token_ids.shape
        # Embed text tokens
        text_emb = self.word_embed(text_token_ids) + self.pos_embed[:, :T, :]
        
        # Create causal mask for auto-regressive decoding
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=text_token_ids.device)
        
        # Decode conditioned on sensor_prefix_tokens (memory)
        decoded_hidden = self.transformer_decoder(
            tgt=text_emb,
            memory=sensor_prefix_tokens,
            tgt_mask=causal_mask
        )
        
        logits = self.lm_head(decoded_hidden)
        return logits

    @torch.no_grad()
    def generate_caption(self, sensor_tokens: torch.Tensor, max_len: int = 24) -> str:
        """
        Greedy auto-regressive generation of natural language caption from sensor tokens.
        """
        device = sensor_tokens.device
        B = sensor_tokens.size(0)
        
        # Start with <bos> token
        generated_ids = [self.tokenizer.bos_id]
        
        for _ in range(max_len):
            curr_input = torch.tensor([generated_ids], dtype=torch.long, device=device)
            logits = self.forward(curr_input, sensor_tokens)
            next_token_logits = logits[0, -1, :]
            
            # Select highest probability token (greedy)
            next_token = torch.argmax(next_token_logits).item()
            
            if next_token == self.tokenizer.eos_id:
                break
                
            generated_ids.append(next_token)
            
        return self.tokenizer.decode(generated_ids[1:])
