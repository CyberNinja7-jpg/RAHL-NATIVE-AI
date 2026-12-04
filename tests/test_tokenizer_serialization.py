import unittest
import tempfile
from pathlib import Path

from tokenizer.tokenizer import RAHLTokenizer
from tokenizer.serialization import save_tokenizer, load_tokenizer


class TestTokenizerSerialization(unittest.TestCase):

    def test_save_and_load(self):

        documents = [
            "def hello():\n    print('Hello RAHL')",
            "def add(a, b):\n    return a + b",
            "class RAHL:\n    pass"
        ]

        tokenizer = RAHLTokenizer(vocab_size=300)
        tokenizer.train(documents)

        original_ids = tokenizer.encode(
            documents[0],
            code_mode=True
        )

        with tempfile.TemporaryDirectory() as directory:

            filepath = Path(directory) / "tokenizer.json"

            save_tokenizer(tokenizer, filepath)

            restored = RAHLTokenizer()

            load_tokenizer(restored, filepath)

            restored_ids = restored.encode(
                documents[0],
                code_mode=True
            )

            self.assertEqual(original_ids, restored_ids)

            self.assertEqual(
                tokenizer.vocab_size,
                restored.vocab_size
            )

            self.assertTrue(restored.trained)


if __name__ == "__main__":
    unittest.main()
