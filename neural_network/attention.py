import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_network.config import config


class CausalSelfAttention(nn.Module):
    """
    RAHL multi-head causal self-attention.

    Allows each token to attend to previous tokens
    without accessing future tokens.
    """

    def __init__(self):
        super().__init__()

        if config.EMBEDDING_DIM % config.NUM_HEADS != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        self.num_heads = config.NUM_HEADS
        self.head_dim = config.EMBEDDING_DIM // config.NUM_HEADS

        self.qkv = nn.Linear(
            config.EMBEDDING_DIM,
            3 * config.EMBEDDING_DIM,
            bias=config.USE_BIAS
        )

        self.output_projection = nn.Linear(
            config.EMBEDDING_DIM,
            config.EMBEDDING_DIM,
            bias=config.USE_BIAS
        )

        self.attention_dropout = nn.Dropout(config.DROPOUT)
        self.residual_dropout = nn.Dropout(config.DROPOUT)

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    config.CONTEXT_LENGTH,
                    config.CONTEXT_LENGTH
                )
            ).view(1, 1, config.CONTEXT_LENGTH, config.CONTEXT_LENGTH)
        )

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        query, key, value = qkv.unbind(0)

        attention_scores = (
            query @ key.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        mask = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]

        attention_scores = attention_scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        output = attention_weights @ value

        output = output.transpose(1, 2).contiguous()

        output = output.reshape(
            batch_size,
            sequence_length,
            embedding_dim
        )

        output = self.output_projection(output)

        return self.residual_dropout(output)
