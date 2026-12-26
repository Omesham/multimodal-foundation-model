"""GPT-style decoder-only Transformer language model."""

import torch
from torch import nn

from src.models.embeddings import TokenEmbedding
from src.models.normalization import RMSNorm
from src.models.transformer_block import TransformerBlock
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LanguageModel(nn.Module):
    """Autoregressive Transformer for next-token prediction."""

    def __init__(self, vocab_size: int, embedding_dim: int,
                 num_heads: int, num_layers: int,
                 feedforward_dim: int, dropout: float) -> None:
        """Initialize embeddings, Transformer blocks and output head."""
        super().__init__()

        if num_layers <= 0:
            raise ValueError("Number of Transformer layers must be positive.")

        self.embedding = TokenEmbedding(vocab_size, embedding_dim)

        # Create independent Transformer blocks.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                feedforward_dim,
                dropout
            )
            for _ in range(num_layers)
        ])

        self.final_norm = RMSNorm(embedding_dim)

        # Produce one prediction score per vocabulary token.
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias=False)

        # Initialize model parameters from scratch.
        self.apply(self._initialize_weights)

        # Share input embedding and output prediction weights.
        self.lm_head.weight = self.embedding.embedding.weight

        logger.info("Language model initialized: %d layers, %s parameters",
                    num_layers, f"{sum(p.numel() for p in self.parameters()):,}")

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize linear and embedding weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Generate vocabulary prediction scores at every token position."""

        # Convert token IDs into dense embeddings.
        x = self.embedding(input_ids)

        # Pass representations through successive Transformer blocks.
        for block in self.blocks:
            x = block(x)

        # Normalize and generate next-token prediction scores.
        x = self.final_norm(x)

        return self.lm_head(x)
