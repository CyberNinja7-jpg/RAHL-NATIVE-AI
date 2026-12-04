from collections import Counter

from tokenizer.byte_encoder import encode_bytes
from tokenizer.pre_tokenizer import pre_tokenize
from tokenizer.special_tokens import SPECIAL_TOKENS


class ByteLevelBPE:
    """RAHL's Byte-Level BPE tokenizer engine."""

    def __init__(self, vocab_size=16000):
        self.vocab_size = vocab_size
        self.merges = []
        self.merge_ranks = {}
        self.trained = False

    def train(self, texts):
        """Learn BPE merges from a collection of training texts."""

        word_counts = Counter()

        for text in texts:
            for piece in pre_tokenize(text):
                encoded = encode_bytes(piece)

                if encoded:
                    word_counts[tuple(encoded)] += 1

        available_merges = (
            self.vocab_size - 256 - len(SPECIAL_TOKENS)
        )

        if available_merges < 0:
            raise ValueError("Vocabulary size is too small.")

        for _ in range(available_merges):

            pair_counts = Counter()

            for symbols, frequency in word_counts.items():
                for index in range(len(symbols) - 1):
                    pair = (
                        symbols[index],
                        symbols[index + 1]
                    )
                    pair_counts[pair] += frequency

            if not pair_counts:
                break

            best_pair, frequency = pair_counts.most_common(1)[0]

            if frequency < 2:
                break

            merged_symbol = "".join(best_pair)

            new_word_counts = Counter()

            for symbols, word_frequency in word_counts.items():

                new_symbols = []
                index = 0

                while index < len(symbols):

                    if (
                        index < len(symbols) - 1
                        and symbols[index] == best_pair[0]
                        and symbols[index + 1] == best_pair[1]
                    ):
                        new_symbols.append(merged_symbol)
                        index += 2
                    else:
                        new_symbols.append(symbols[index])
                        index += 1

                new_word_counts[tuple(new_symbols)] += word_frequency

            self.merges.append(best_pair)
            word_counts = new_word_counts

        self.merge_ranks = {
            pair: rank
            for rank, pair in enumerate(self.merges)
        }

        self.trained = True

        return self

    def encode_piece(self, piece):
        """Convert one text piece into BPE tokens."""

        if not self.trained:
            raise RuntimeError("Tokenizer has not been trained.")

        symbols = list(encode_bytes(piece))

        while len(symbols) > 1:

            candidates = [
                (
                    self.merge_ranks.get(
                        (symbols[index], symbols[index + 1]),
                        float("inf")
                    ),
                    index
                )
                for index in range(len(symbols) - 1)
            ]

            rank, index = min(candidates)

            if rank == float("inf"):
                break

            symbols[index:index + 2] = [
                symbols[index] + symbols[index + 1]
            ]

        return symbols

    def encode(self, text):
        """Convert text into a sequence of BPE tokens."""

        if not self.trained:
            raise RuntimeError("Tokenizer has not been trained.")

        tokens = []

        for piece in pre_tokenize(text):
            tokens.extend(self.encode_piece(piece))

        return tokens
