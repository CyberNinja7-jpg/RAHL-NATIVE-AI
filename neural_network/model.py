import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_network.config import config
from neural_network.embeddings import RAHLTokenPositionEmbeddings
from neural_network.transformer_block import TransformerBlock


class RAHLModel(nn.Module):
    """
    RAHL Native AI - Decoder-only Transformer Language Model.

    Processes token sequences and predicts the next token.
    """

    def __init__(self):
        super().__init__()

        self.embeddings = RAHLTokenPositionEmbeddings()

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock()
            for _ in range(config.NUM_LAYERS)
        ])

        self.final_norm = nn.LayerNorm(
            config.EMBEDDING_DIM
        )

        self.output_head = nn.Linear(
            config.EMBEDDING_DIM,
            config.VOCAB_SIZE,
            bias=False
        )

        # Share input embedding weights with output projection.
        self.output_head.weight = (
            self.embeddings.token_embeddings.embedding.weight
        )

    def forward(self, input_ids, targets=None):

        if input_ids.ndim != 2:
            raise ValueError(
                "Input must have shape (batch_size, sequence_length)."
            )

        if input_ids.size(1) > config.CONTEXT_LENGTH:
            raise ValueError("Input exceeds context length.")

        x = self.embeddings(input_ids)

        for block in self.transformer_blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.output_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, config.VOCAB_SIZE),
                targets.reshape(-1)
            )

        return {
            "logits": logits,
            "loss": loss
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=100,
        temperature=1.0
    ):
        """Generate tokens autoregressively."""

        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        self.eval()

        for _ in range(max_new_tokens):

            input_context = input_ids[
                :, -config.CONTEXT_LENGTH:
            ]

            outputs = self(input_context)

            logits = outputs["logits"][:, -1, :]

            probabilities = F.softmax(
                logits / temperature,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

        return input_ids
