import unittest
from unittest.mock import MagicMock

import torch

from inference.engine import RAHLInference
from tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    SPECIAL_TOKEN_IDS
)


class TestRAHLInference(unittest.TestCase):

    def setUp(self):
        # Create an inference instance without loading real model files.
        self.engine = RAHLInference.__new__(RAHLInference)

        self.engine.device = torch.device("cpu")

        self.engine.tokenizer = MagicMock()

        self.engine.tokenizer.encode.return_value = [10, 11]

        self.engine.tokenizer.decode.return_value = "generated response"

        self.engine.model = MagicMock()

        self.engine.model.generate.return_value = torch.tensor([
            [
                SPECIAL_TOKEN_IDS[BOS_TOKEN],
                10,
                11,
                20,
                21,
                SPECIAL_TOKEN_IDS[EOS_TOKEN],
                30
            ]
        ])

    def test_generates_response(self):

        response = self.engine.generate("Write Python code")

        self.assertEqual(response, "generated response")

        self.engine.model.generate.assert_called_once()

    def test_removes_original_prompt(self):

        self.engine.generate("Write Python code")

        decoded_tokens = self.engine.tokenizer.decode.call_args[0][0]

        self.assertEqual(decoded_tokens, [20, 21])

    def test_stops_at_end_token(self):

        self.engine.generate("Write Python code")

        decoded_tokens = self.engine.tokenizer.decode.call_args[0][0]

        self.assertNotIn(
            SPECIAL_TOKEN_IDS[EOS_TOKEN],
            decoded_tokens
        )

        self.assertNotIn(30, decoded_tokens)

    def test_rejects_empty_prompt(self):

        with self.assertRaises(ValueError):
            self.engine.generate("")

    def test_rejects_invalid_temperature(self):

        with self.assertRaises(ValueError):
            self.engine.generate(
                "Hello",
                temperature=0
            )

    def test_rejects_invalid_token_limit(self):

        with self.assertRaises(ValueError):
            self.engine.generate(
                "Hello",
                max_new_tokens=0
            )

    def test_supports_code_mode(self):

        self.engine.generate(
            "def hello():",
            code_mode=True
        )

        self.engine.tokenizer.encode.assert_called_with(
            "def hello():",
            add_special_tokens=False,
            code_mode=True
        )


if __name__ == "__main__":
    unittest.main()
