import unittest
import torch

from training.dataset import RAHLDataset
from neural_network.config import config


class TestRAHLDataset(unittest.TestCase):

    def test_dataset_creation(self):
        sequences = [
            [10, 11, 12, 13],
            [20, 21, 22]
        ]

        dataset = RAHLDataset(sequences)

        self.assertEqual(len(dataset), 2)

    def test_sequence_lengths(self):
        sequences = [[10, 11, 12, 13]]

        dataset = RAHLDataset(sequences)

        inputs, targets = dataset[0]

        self.assertEqual(
            len(inputs),
            config.CONTEXT_LENGTH
        )

        self.assertEqual(
            len(targets),
            config.CONTEXT_LENGTH
        )

    def test_next_token_alignment(self):
        sequences = [[10, 11, 12]]

        dataset = RAHLDataset(sequences)

        inputs, targets = dataset[0]

        self.assertEqual(inputs[0].item(), 10)
        self.assertEqual(targets[0].item(), 11)

        self.assertEqual(inputs[1].item(), 11)
        self.assertEqual(targets[1].item(), 12)

    def test_padding_targets_are_ignored(self):
        sequences = [[10, 11, 12]]

        dataset = RAHLDataset(sequences)

        inputs, targets = dataset[0]

        self.assertTrue(
            torch.all(targets[2:] == -100)
        )

    def test_empty_sequences(self):
        dataset = RAHLDataset([[], [10]])

        self.assertEqual(len(dataset), 0)


if __name__ == "__main__":
    unittest.main()
