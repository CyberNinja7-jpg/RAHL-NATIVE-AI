import torch.nn as nn

from neural_network.config import config


class FeedForward(nn.Module):
    """
    RAHL feed-forward network.

    Expands token representations into a larger
    hidden dimension, processes them, then projects
    them back to the embedding dimension.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.EMBEDDING_DIM,
                config.HIDDEN_DIM,
                bias=config.USE_BIAS
            ),

            nn.GELU(),

            nn.Linear(
                config.HIDDEN_DIM,
                config.EMBEDDING_DIM,
                bias=config.USE_BIAS
            ),

            nn.Dropout(config.DROPOUT)
        )

    def forward(self, x):
        return self.network(x)
