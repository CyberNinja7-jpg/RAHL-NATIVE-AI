from tokenizer.bpe import ByteLevelBPE
from tokenizer.vocabulary import Vocabulary
from tokenizer.indentation import process_indentation
from tokenizer.byte_encoder import decode_bytes
from tokenizer.special_tokens import (
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    INDENT_TOKEN,
    DEDENT_TOKEN,
    SPECIAL_TOKEN_IDS,
)


class RAHLTokenizer:
    """Complete tokenizer interface for RAHL Native AI."""

    def __init__(self, vocab_size=16000):
        self.bpe = ByteLevelBPE(vocab_size)
        self.vocabulary = Vocabulary()
        self.trained = False

    def train(self, texts):
        """Train BPE and construct the vocabulary."""

        self.bpe.train(texts)

        self.vocabulary.build(self.bpe.merges)

        self.trained = True
        return self

    def encode(
        self,
        text,
        add_special_tokens=True,
        code_mode=False
    ):
        """Convert text into numerical token IDs."""

        if not self.trained:
            raise RuntimeError("RAHL tokenizer has not been trained.")

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if code_mode:
            text = process_indentation(text)

        token_ids = []

        if add_special_tokens:
            token_ids.append(SPECIAL_TOKEN_IDS[BOS_TOKEN])

        markers = {
            INDENT_TOKEN,
            DEDENT_TOKEN
        }

        import re

        pattern = re.compile(
            r"(<INDENT>|<DEDENT>)"
        )

        parts = pattern.split(text)

        for part in parts:

            if not part:
                continue

            if part in markers:
                token_ids.append(
                    SPECIAL_TOKEN_IDS[part]
                )
                continue

            tokens = self.bpe.encode(part)

            for token in tokens:
                token_id = self.vocabulary.token_to_id.get(
                    token,
                    SPECIAL_TOKEN_IDS[UNK_TOKEN]
                )

                token_ids.append(token_id)

        if add_special_tokens:
            token_ids.append(SPECIAL_TOKEN_IDS[EOS_TOKEN])

        return token_ids

    def decode(self, token_ids):
        """Convert numerical token IDs back into readable text."""

        if not self.trained:
            raise RuntimeError("RAHL tokenizer has not been trained.")

        byte_tokens = []

        for token_id in token_ids:

            token = self.vocabulary.id_to_token.get(token_id)

            if token is None:
                raise ValueError(f"Invalid token ID: {token_id}")

            if token in {
                BOS_TOKEN,
                EOS_TOKEN,
                INDENT_TOKEN,
                DEDENT_TOKEN,
                UNK_TOKEN
            }:
                continue

            byte_tokens.append(token)

        return decode_bytes("".join(byte_tokens))

    @property
    def vocab_size(self):
        return self.vocabulary.size
