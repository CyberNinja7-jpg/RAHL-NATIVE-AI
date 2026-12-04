from tokenizer.byte_encoder import BYTE_ENCODER
from tokenizer.special_tokens import SPECIAL_TOKENS


class Vocabulary:
    """Manages token-to-ID mappings for RAHL Native AI."""

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}

    def build(self, merges):
        """Build vocabulary from base bytes and learned BPE merges."""

        tokens = list(SPECIAL_TOKENS)

        # Add all 256 byte-level symbols.
        tokens.extend(BYTE_ENCODER.values())

        # Add symbols created during BPE training.
        for left, right in merges:
            merged_token = left + right

            if merged_token not in tokens:
                tokens.append(merged_token)

        self.token_to_id = {
            token: index
            for index, token in enumerate(tokens)
        }

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        return self

    def encode_tokens(self, tokens):
        """Convert token strings into numerical IDs."""

        return [
            self.token_to_id[token]
            for token in tokens
        ]

    def decode_ids(self, token_ids):
        """Convert numerical IDs back into token strings."""

        return [
            self.id_to_token[token_id]
            for token_id in token_ids
        ]

    @property
    def size(self):
        return len(self.token_to_id)
