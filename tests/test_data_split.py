import tempfile
import unittest
from pathlib import Path

from training.split_data import split_dataset


class TestDataSplit(unittest.TestCase):

    def test_split_creates_both_datasets(self):

        documents = [
            f"def function_{i}():\n    return {i}"
            for i in range(100)
        ]

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            result = split_dataset(
                documents,
                processed_dir=root / "processed",
                validation_dir=root / "validation",
                validation_ratio=0.2
            )

            self.assertGreater(
                result["training_documents"], 0
            )

            self.assertGreater(
                result["validation_documents"], 0
            )

            self.assertEqual(
                result["training_documents"]
                + result["validation_documents"],
                len(documents)
            )

    def test_invalid_ratio(self):

        with self.assertRaises(ValueError):
            split_dataset(
                ["code one", "code two"],
                validation_ratio=1.0
            )

    def test_existing_files_are_preserved(self):

        documents = [
            f"def function_{i}(): return {i}"
            for i in range(100)
        ]

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)
            processed = root / "processed"
            validation = root / "validation"

            processed.mkdir()
            validation.mkdir()

            existing_file = processed / "important.py"
            existing_file.write_text(
                "print('Keep this file')",
                encoding="utf-8"
            )

            split_dataset(
                documents,
                processed_dir=processed,
                validation_dir=validation
            )

            self.assertTrue(existing_file.exists())


if __name__ == "__main__":
    unittest.main()
