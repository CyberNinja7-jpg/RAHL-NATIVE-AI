from tokenizer.tokenizer import RAHLTokenizer
from tokenizer.serialization import save_tokenizer


def train_tokenizer(
    documents,
    output_path="tokenizer/rahl_tokenizer.json"
):
    """Train and save RAHL's custom 16K tokenizer."""

    if not documents:
        raise ValueError(
            "Cannot train tokenizer without documents."
        )

    print("Training RAHL tokenizer...")

    tokenizer = RAHLTokenizer(vocab_size=16000)

    tokenizer.train(documents)

    save_tokenizer(tokenizer, output_path)

    print(f"Tokenizer saved to {output_path}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    return tokenizer
