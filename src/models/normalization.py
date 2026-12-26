"""Root mean square normalization for Transformer layers."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Normalize each token's features using their root mean square."""

    def __init__(self, embedding_dim: int, eps: float = 1e-6) -> None:
        """Initialize learnable scaling weights."""
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize features while preserving input precision."""

        # Calculate normalization in float32 for numerical stability.
        normalized = x.float() * torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )

        return (normalized * self.weight).to(x.dtype)
