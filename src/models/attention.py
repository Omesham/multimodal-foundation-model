"""Attention components for the language Transformer."""

import torch
from torch import nn

from src.utils.logger import get_logger

logger = get_logger(__name__)


class QKVProjection(nn.Module):
    """Project token embeddings into multi-head queries, keys and values."""

    def __init__(self, embedding_dim: int, num_heads: int) -> None:
        """Initialize learnable projection matrices."""
        super().__init__()

        if embedding_dim <= 0 or num_heads <= 0 or embedding_dim % num_heads:
            raise ValueError("Embedding dimension must be divisible by positive heads.")

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Learn independent transformations for Q, K and V.
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)

        logger.info("QKV initialized: heads=%d, head_dim=%d",
                    self.num_heads, self.head_dim)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Separate projected embeddings into attention heads."""
        batch, sequence, _ = x.shape
        return x.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate queries, keys and values for each attention head."""
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        return q, k, v


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with rotary position embeddings."""

    def __init__(self, embedding_dim: int, num_heads: int, dropout: float) -> None:
        """Initialize attention projections and positional encoding."""
        super().__init__()

        from src.models.rope import RotaryPositionEmbedding

        self.qkv = QKVProjection(embedding_dim, num_heads)
        self.rope = RotaryPositionEmbedding(self.qkv.head_dim)
        self.scale = self.qkv.head_dim ** -0.5

        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim, bias=False)

        logger.info("Initialized causal self-attention with %d heads", num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute contextual representations without accessing future tokens."""
        batch, sequence, dimension = x.shape

        # Generate queries, keys and values.
        q, k, v = self.qkv(x)

        # Apply rotary positional information.
        q = self.rope(q)
        k = self.rope(k)

        # Calculate scaled attention scores.
        scores = (q @ k.transpose(-2, -1)) * self.scale

        # Prevent tokens from attending to future positions.
        mask = torch.ones(sequence, sequence, device=x.device, dtype=torch.bool)
        mask = torch.triu(mask, diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

        # Convert scores into attention weights.
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # Compute weighted combinations of values.
        context = weights @ v

        # Concatenate all attention heads.
        context = context.transpose(1, 2).reshape(batch, sequence, dimension)

        # Mix information across heads.
        return self.output_projection(context)
