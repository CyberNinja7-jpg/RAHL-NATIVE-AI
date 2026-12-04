import torch
import torch.nn as nn

from neural_network.config import config


class TokenEmbeddings(nn.Module):
    """Convert token IDs into learned vector representations."""

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            config.VOCAB_SIZE,
            config.EMBEDDING_DIM
        )

    def forward(self, token_ids):
        return self.embedding(token_ids)


class PositionalEmbeddings(nn.Module):
    """Represent the position of each token in a sequence."""

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            config.CONTEXT_LENGTH,
            config.EMBEDDING_DIM
        )

    def forward(self, token_ids):
        sequence_length = token_ids.size(1)

        if sequence_length > config.CONTEXT_LENGTH:
            raise ValueError("Sequence exceeds RAHL context length.")

        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        return self.embedding(positions)


class RAHLTokenPositionEmbeddings(nn.Module):
    """Combine token and positional embeddings."""

    def __init__(self):
        super().__init__()

        self.token_embeddings = TokenEmbeddings()
        self.position_embeddings = PositionalEmbeddings()

    def forward(self, token_ids):
        token_vectors = self.token_embeddings(token_ids)
        position_vectors = self.position_embeddings(token_ids)

        return token_vectors + position_vectors
