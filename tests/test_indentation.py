import unittest

from tokenizer.indentation import process_indentation
from tokenizer.special_tokens import INDENT_TOKEN, DEDENT_TOKEN


class TestIndentation(unittest.TestCase):

    def test_detect_indent(self):
        code = "def hello():\n    print('Hello')\n"

        result = process_indentation(code)

        self.assertIn(INDENT_TOKEN, result)

    def test_detect_dedent(self):
        code = "def hello():\n    print('Hello')\nprint('Done')\n"

        result = process_indentation(code)

        self.assertIn(DEDENT_TOKEN, result)

    def test_nested_indentation(self):
        code = (
            "def hello():\n"
            "    if True:\n"
            "        print('Hello')\n"
        )

        result = process_indentation(code)

        self.assertEqual(result.count(INDENT_TOKEN), 2)
        self.assertEqual(result.count(DEDENT_TOKEN), 2)

    def test_invalid_indentation(self):
        code = (
            "def hello():\n"
            "    print('Hello')\n"
            "  print('Invalid')\n"
        )

        with self.assertRaises(ValueError):
            process_indentation(code)


if __name__ == "__main__":
    unittest.main()
