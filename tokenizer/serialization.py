import json
from pathlib import Path

from tokenizer.bpe import ByteLevelBPE
from tokenizer.vocabulary import Vocabulary


def save_tokenizer(tokenizer, filepath):
    """Save a trained RAHL tokenizer to a JSON file."""

    if not tokenizer.trained:
        raise RuntimeError("Cannot save an untrained tokenizer.")

    data = {
        "vocab_size": tokenizer.bpe.vocab_size,
        "merges": [list(pair) for pair in tokenizer.bpe.merges],
        "vocabulary": tokenizer.vocabulary.token_to_id
    }

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_tokenizer(tokenizer, filepath):
    """Load a previously trained RAHL tokenizer."""

    path = Path(filepath)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    tokenizer.bpe = ByteLevelBPE(data["vocab_size"])

    tokenizer.bpe.merges = [
        tuple(pair)
        for pair in data["merges"]
    ]

    tokenizer.bpe.merge_ranks = {
        pair: rank
        for rank, pair in enumerate(tokenizer.bpe.merges)
    }

    tokenizer.bpe.trained = True

    tokenizer.vocabulary = Vocabulary()
    tokenizer.vocabulary.token_to_id = {
        token: int(token_id)
        for token, token_id in data["vocabulary"].items()
    }

    tokenizer.vocabulary.id_to_token = {
        token_id: token
        for token, token_id in tokenizer.vocabulary.token_to_id.items()
    }

    tokenizer.trained = True

    return tokenizer
