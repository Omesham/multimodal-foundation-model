"""Position-wise feedforward network for Transformer blocks."""

import torch
from torch import nn

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeedForward(nn.Module):
    """Transform each token independently using two linear layers and GELU."""

    def __init__(self, embedding_dim: int, feedforward_dim: int, dropout: float) -> None:
        """Initialize expansion, activation and projection layers."""
        super().__init__()

        if embedding_dim <= 0 or feedforward_dim <= 0:
            raise ValueError("Layer dimensions must be positive.")

        self.expand = nn.Linear(embedding_dim, feedforward_dim)
        self.activation = nn.GELU()
        self.project = nn.Linear(feedforward_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        logger.info("FFN initialized: %d -> %d -> %d",
                    embedding_dim, feedforward_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply nonlinear transformations to each token."""

        # Expand token features.
        x = self.expand(x)

        # Introduce nonlinearity.
        x = self.activation(x)

        # Project back to the embedding dimension.
        x = self.project(x)

        return self.dropout(x)
