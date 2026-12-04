import unittest
import tempfile
from pathlib import Path

from tokenizer.tokenizer import RAHLTokenizer
from tokenizer.byte_encoder import encode_bytes, decode_bytes
from tokenizer.pre_tokenizer import pre_tokenize
from tokenizer.serialization import save_tokenizer, load_tokenizer


class TestRAHLTokenizer(unittest.TestCase):

    def setUp(self):
        self.training_data = [
            "def hello():\n    print('Hello RAHL')",
            "def calculate():\n    return 10 + 20",
            "RAHL Native AI",
            "RAHL Native AI",
            "Hello world",
            "Hello world",
        ]

        self.tokenizer = RAHLTokenizer(vocab_size=300)
        self.tokenizer.train(self.training_data)

    def test_byte_encoding(self):
        text = "Hello RAHL 世界 🚀"
        encoded = encode_bytes(text)
        decoded = decode_bytes(encoded)

        self.assertEqual(text, decoded)

    def test_pre_tokenizer(self):
        text = "Hello RAHL!"
        pieces = pre_tokenize(text)

        self.assertEqual("".join(pieces), text)

    def test_encode_decode(self):
        text = "Hello RAHL Native AI"

        token_ids = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(token_ids)

        self.assertEqual(text, decoded)

    def test_unicode_encoding(self):
        text = "RAHL AI – Kenya 🇰🇪"

        token_ids = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(token_ids)

        self.assertEqual(text, decoded)

    def test_special_tokens(self):
        token_ids = self.tokenizer.encode("Hello RAHL")

        self.assertGreaterEqual(len(token_ids), 2)

    def test_save_and_load(self):
        text = "RAHL Native AI"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"

            save_tokenizer(self.tokenizer, path)

            new_tokenizer = RAHLTokenizer()
            load_tokenizer(new_tokenizer, path)

            original_ids = self.tokenizer.encode(text)
            loaded_ids = new_tokenizer.encode(text)

            self.assertEqual(original_ids, loaded_ids)

    def test_vocabulary_size(self):
        self.assertGreater(self.tokenizer.vocab_size, 0)
        self.assertLessEqual(self.tokenizer.vocab_size, 300)


if __name__ == "__main__":
    unittest.main()
