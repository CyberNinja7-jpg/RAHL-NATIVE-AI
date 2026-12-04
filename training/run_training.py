import argparse

from neural_network.model import RAHLModel
from neural_network.config import config

from training.data_loader import load_code_files
from training.split_data import split_dataset
from training.train_tokenizer import train_tokenizer
from training.prepare_data import prepare_token_sequences
from training.dataset import RAHLDataset
from training.trainer import RAHLTrainer


def run_training(data_directory):
    """Run RAHL's complete training and validation pipeline."""

    print("\n=== RAHL NATIVE AI TRAINING ===")

    # 1. Load and validate raw programming documents.
    print("\n[1/6] Loading programming dataset...")

    documents = load_code_files(data_directory)

    print(f"Loaded {len(documents)} valid documents.")

    # 2. Split the current documents.
    print("\n[2/6] Splitting dataset...")

    split_result = split_dataset(documents)

    training_documents = split_result["training_data"]
    validation_documents = split_result["validation_data"]

    print(f"Training documents: {len(training_documents)}")
    print(f"Validation documents: {len(validation_documents)}")

    # 3. Train tokenizer only on training documents.
    print("\n[3/6] Training RAHL tokenizer...")

    tokenizer = train_tokenizer(training_documents)

    # 4. Prepare both datasets using the same tokenizer.
    print("\n[4/6] Preparing token sequences...")

    config.VOCAB_SIZE = tokenizer.vocab_size

    training_sequences = prepare_token_sequences(
        training_documents,
        tokenizer
    )

    validation_sequences = prepare_token_sequences(
        validation_documents,
        tokenizer
    )

    training_dataset = RAHLDataset(training_sequences)
    validation_dataset = RAHLDataset(validation_sequences)

    print(f"Training samples: {len(training_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # 5. Initialize the neural network.
    print("\n[5/6] Initializing RAHL neural network...")

    model = RAHLModel()

    # 6. Train and evaluate.
    print("\n[6/6] Starting training...")

    trainer = RAHLTrainer(
        model,
        training_dataset,
        validation_dataset
    )

    trained_model = trainer.train()

    print("\nRAHL training pipeline completed successfully.")

    return trained_model, tokenizer


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train RAHL Native AI."
    )

    parser.add_argument(
        "--data",
        required=True,
        help="Directory containing raw programming files."
    )

    args = parser.parse_args()

    run_training(args.data)
