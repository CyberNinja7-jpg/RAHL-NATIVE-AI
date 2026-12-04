import unittest
import torch

from tokenizer.tokenizer import RAHLTokenizer
from neural_network.model import RAHLModel


class TestRAHLIntegration(unittest.TestCase):

    def setUp(self):
        self.training_data = [
            "def hello():\n    print('Hello RAHL')",
            "def add(a, b):\n    return a + b",
            "class RAHL:\n    pass",
        ]

        self.tokenizer = RAHLTokenizer(vocab_size=300)
        self.tokenizer.train(self.training_data)

        self.model = RAHLModel()
        self.model.eval()

    def test_tokenizer_to_neural_network(self):
        code = "def hello():\n    print('Hello RAHL')"

        token_ids = self.tokenizer.encode(code)

        input_tensor = torch.tensor(
            [token_ids],
            dtype=torch.long
        )

        output = self.model(input_tensor)

        self.assertEqual(
            output["logits"].shape[0],
            1
        )

        self.assertEqual(
            output["logits"].shape[1],
            len(token_ids)
        )

    def test_token_ids_are_valid(self):
        token_ids = self.tokenizer.encode("RAHL Native AI")

        self.assertTrue(
            all(0 <= token_id < 16000 for token_id in token_ids)
        )

    def test_model_generates_tokens(self):
        token_ids = self.tokenizer.encode("def hello():")

        input_tensor = torch.tensor([token_ids])

        generated = self.model.generate(
            input_tensor,
            max_new_tokens=5
        )

        self.assertEqual(
            generated.shape[1],
            len(token_ids) + 5
        )


if __name__ == "__main__":
    unittest.main()
