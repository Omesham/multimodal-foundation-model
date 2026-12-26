"""Learnable token embeddings for the language Transformer."""

import torch
from torch import nn

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TokenEmbedding(nn.Module):
    """Map token IDs to learnable dense vectors."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        """Initialize the token embedding table."""
        super().__init__()

        if vocab_size <= 0 or embedding_dim <= 0:
            raise ValueError("Vocabulary size and embedding dimension must be positive.")

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        logger.info("Initialized token embeddings: vocab=%d, dim=%d",
                    vocab_size, embedding_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Convert token IDs into embeddings of shape [batch, sequence, dimension]."""
        return self.embedding(input_ids)
