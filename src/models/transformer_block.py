"""Transformer decoder block with pre-normalization and residual connections."""

import torch
from torch import nn

from src.models.attention import CausalSelfAttention
from src.models.feedforward import FeedForward
from src.models.normalization import RMSNorm
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TransformerBlock(nn.Module):
    """Combine causal self-attention and feedforward transformations."""

    def __init__(self, embedding_dim: int, num_heads: int,
                 feedforward_dim: int, dropout: float) -> None:
        """Initialize the components of a Transformer block."""
        super().__init__()

        self.norm1 = RMSNorm(embedding_dim)
        self.norm2 = RMSNorm(embedding_dim)

        self.attention = CausalSelfAttention(embedding_dim, num_heads, dropout)
        self.feedforward = FeedForward(embedding_dim, feedforward_dim, dropout)

        logger.info("Transformer block initialized successfully.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process token embeddings through both residual connections."""

        # Normalize, apply attention and preserve the original input.
        x = x + self.attention(self.norm1(x))

        # Normalize, apply the feedforward network and preserve its input.
        x = x + self.feedforward(self.norm2(x))

        return x
