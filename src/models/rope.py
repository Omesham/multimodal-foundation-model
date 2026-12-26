"""Rotary positional embeddings for multi-head self-attention."""

import torch
from torch import nn


class RotaryPositionEmbedding(nn.Module):
    """Encode token positions by rotating pairs of features."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        """Initialize rotation frequencies."""
        super().__init__()

        if head_dim <= 0 or head_dim % 2:
            raise ValueError("Head dimension must be positive and even.")

        # Each pair of features rotates at a different frequency.
        frequencies = 1.0 / (
            base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )

        self.register_buffer("frequencies", frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply positional rotations to queries or keys."""
        sequence_length = x.size(2)

        # Generate token positions.
        positions = torch.arange(sequence_length, device=x.device)

        # Calculate rotation angles for each position.
        angles = torch.outer(positions.float(), self.frequencies)

        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)

        # Separate adjacent feature pairs.
        even = x[..., 0::2]
        odd = x[..., 1::2]

        # Apply the two-dimensional rotation formula.
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos

        return torch.stack(
            (rotated_even, rotated_odd), dim=-1
        ).flatten(-2)
