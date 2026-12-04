"""
RAHL Native AI - Tokenizer

Implements RAHL's custom byte-level BPE tokenizer.
Initial vocabulary target: 16,000 tokens.
Supports INDENT and DEDENT for code indentation.
"""

__version__ = "0.1.0"
VOCAB_SIZE = 16000
