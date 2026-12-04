import unittest

from training.validate_data import validate_documents


class TestDataValidation(unittest.TestCase):

    def test_removes_empty_documents(self):
        documents = ["", "   ", "print('RAHL')"]

        valid, report = validate_documents(documents)

        self.assertEqual(len(valid), 1)
        self.assertEqual(report["empty"], 2)

    def test_removes_duplicates(self):
        documents = [
            "print('RAHL')",
            "print('RAHL')",
            "print('Hello')"
        ]

        valid, report = validate_documents(documents)

        self.assertEqual(len(valid), 2)
        self.assertEqual(report["duplicates"], 1)

    def test_rejects_invalid_types(self):
        documents = [
            "print('RAHL')",
            123,
            None
        ]

        valid, report = validate_documents(documents)

        self.assertEqual(len(valid), 1)
        self.assertEqual(report["invalid"], 2)

    def test_rejects_large_documents(self):
        documents = [
            "print('RAHL')",
            "A" * 100
        ]

        valid, report = validate_documents(
            documents,
            max_characters=50
        )

        self.assertEqual(len(valid), 1)
        self.assertEqual(report["too_large"], 1)

    def test_rejects_non_list_input(self):
        with self.assertRaises(TypeError):
            validate_documents("print('RAHL')")


if __name__ == "__main__":
    unittest.main()
