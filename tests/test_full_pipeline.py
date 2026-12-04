import unittest
from unittest.mock import patch

import torch

from tokenizer.tokenizer import RAHLTokenizer
from training.prepare_data import prepare_token_sequences
from training.dataset import RAHLDataset
from training.trainer import RAHLTrainer
from training.config import training_config

from neural_network.config import config
from neural_network.model import RAHLModel


class TestFullPipeline(unittest.TestCase):

    @patch("training.trainer.save_checkpoint")
    def test_tokenizer_to_training(self, mock_save):

        documents = [
            "def hello():\n    print('Hello RAHL')",
            "def add(a, b):\n    return a + b",
            "class RAHL:\n    pass"
        ]

        tokenizer = RAHLTokenizer(vocab_size=300)
        tokenizer.train(documents)

        token_sequences = prepare_token_sequences(
            documents,
            tokenizer
        )

        dataset = RAHLDataset(token_sequences)

        self.assertGreater(len(dataset), 0)

        old_vocab_size = config.VOCAB_SIZE

        try:
            config.VOCAB_SIZE = tokenizer.vocab_size

            model = RAHLModel()

            with patch.object(training_config, "DEVICE", "cpu"):
                trainer = RAHLTrainer(model, dataset)
                trained_model = trainer.train()

            self.assertIsNotNone(trained_model)
            self.assertGreater(trainer.step, 0)
            self.assertTrue(mock_save.called)

        finally:
            config.VOCAB_SIZE = old_vocab_size


if __name__ == "__main__":
    unittest.main()
