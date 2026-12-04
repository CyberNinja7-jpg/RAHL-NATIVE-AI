from tokenizer.bpe import ByteLevelBPE
from tokenizer.vocabulary import Vocabulary
from tokenizer.tokenizer import RAHLTokenizer
from tokenizer.serialization import save_tokenizer


def train_tokenizer(documents, output_path="tokenizer/rahl_tokenizer.json"):
    """Train and save RAHL's custom tokenizer."""

    if not documents:
        raise ValueError("Cannot train tokenizer without documents.")

    print("Training RAHL tokenizer...")

    bpe = ByteLevelBPE(vocab_size=16000)
    bpe.train(documents)

    vocabulary = Vocabulary()
    vocabulary.build(bpe.merges)

    tokenizer = RAHLTokenizer()
    tokenizer.bpe = bpe
    tokenizer.vocabulary = vocabulary

    save_tokenizer(tokenizer, output_path)

    print(f"Tokenizer saved to {output_path}")
    print(f"Vocabulary size: {vocabulary.size}")

    return tokenizer
