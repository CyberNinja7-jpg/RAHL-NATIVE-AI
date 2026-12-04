import torch.nn as nn

from neural_network.config import config
from neural_network.attention import CausalSelfAttention
from neural_network.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """
    RAHL Transformer Block.

    Combines causal self-attention and feed-forward
    processing with residual connections and normalization.
    """

    def __init__(self):
        super().__init__()

        self.attention_norm = nn.LayerNorm(
            config.EMBEDDING_DIM
        )

        self.attention = CausalSelfAttention()

        self.feed_forward_norm = nn.LayerNorm(
            config.EMBEDDING_DIM
        )

        self.feed_forward = FeedForward()

    def forward(self, x):

        # Attention with residual connection
        x = x + self.attention(
            self.attention_norm(x)
        )

        # Feed-forward with residual connection
        x = x + self.feed_forward(
            self.feed_forward_norm(x)
        )

        return x
