import torch
from torch.utils.data import Dataset

from neural_network.config import config
from tokenizer.special_tokens import PAD_TOKEN, SPECIAL_TOKEN_IDS


class RAHLDataset(Dataset):
    """Prepare fixed-length sequences for next-token prediction."""

    def __init__(self, token_sequences):
        self.samples = []
        self.context_length = config.CONTEXT_LENGTH

        pad_id = SPECIAL_TOKEN_IDS[PAD_TOKEN]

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

                input_ids = chunk[:-1]
                targets = chunk[1:]

                padding_length = self.context_length - len(input_ids)

                input_ids = input_ids + [pad_id] * padding_length
                targets = targets + [-100] * padding_length

                self.samples.append((
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(targets, dtype=torch.long)
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
