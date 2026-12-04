import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.dataset import RAHLDataset
from training.trainer import RAHLTrainer
from training.config import training_config


class DummyModel(nn.Module):
    """Small model used to test the training engine."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(4))

    def forward(self, input_ids, targets=None):
        batch_size, sequence_length = input_ids.shape

        logits = self.logits.view(1, 1, 4).expand(
            batch_size,
            sequence_length,
            4
        )

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, 4),
                targets.reshape(-1)
            )

        return {
            "logits": logits,
            "loss": loss
        }


class TestTrainingPipeline(unittest.TestCase):

    @patch("training.trainer.save_checkpoint")
    def test_training_completes(self, mock_save):

        dataset = RAHLDataset([
            [1, 2, 3, 1, 2, 3]
        ])

        model = DummyModel()

        with patch.object(training_config, "DEVICE", "cpu"):
            trainer = RAHLTrainer(model, dataset)
            trained_model = trainer.train()

        self.assertIsNotNone(trained_model)
        self.assertGreater(trainer.step, 0)
        self.assertTrue(mock_save.called)


if __name__ == "__main__":
    unittest.main()
