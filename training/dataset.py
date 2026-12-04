import torch
from torch.utils.data import Dataset

from neural_network.config import config


class RAHLDataset(Dataset):
    """Prepare token sequences for next-token prediction."""

    def __init__(self, token_sequences):
        self.samples = []
        self.context_length = config.CONTEXT_LENGTH

        for sequence in token_sequences:
            if len(sequence) < 2:
                continue

            for start in range(
                0,
                len(sequence) - 1,
                self.context_length
            ):
                chunk = sequence[
                    start:start + self.context_length + 1
                ]

                if len(chunk) < 2:
                    continue

                self.samples.append(
                    torch.tensor(chunk, dtype=torch.long)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence = self.samples[index]

        input_ids = sequence[:-1]
        targets = sequence[1:]

        return input_ids, targets
