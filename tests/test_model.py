import unittest
import torch

from neural_network.model import RAHLModel
from neural_network.config import config


class TestRAHLModel(unittest.TestCase):

    def setUp(self):
        self.model = RAHLModel()
        self.model.eval()

    def test_forward_pass(self):
        input_ids = torch.randint(
            0,
            config.VOCAB_SIZE,
            (2, 20)
        )

        output = self.model(input_ids)

        self.assertEqual(
            output["logits"].shape,
            (2, 20, config.VOCAB_SIZE)
        )

    def test_training_loss(self):
        input_ids = torch.randint(
            0,
            config.VOCAB_SIZE,
            (2, 20)
        )

        targets = torch.randint(
            0,
            config.VOCAB_SIZE,
            (2, 20)
        )

        output = self.model(input_ids, targets)

        self.assertIsNotNone(output["loss"])
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_generation(self):
        input_ids = torch.randint(
            0,
            config.VOCAB_SIZE,
            (1, 5)
        )

        generated = self.model.generate(
            input_ids,
            max_new_tokens=5
        )

        self.assertEqual(generated.shape[1], 10)

    def test_context_limit(self):
        input_ids = torch.randint(
            0,
            config.VOCAB_SIZE,
            (1, config.CONTEXT_LENGTH + 1)
        )

        with self.assertRaises(ValueError):
            self.model(input_ids)


if __name__ == "__main__":
    unittest.main()
