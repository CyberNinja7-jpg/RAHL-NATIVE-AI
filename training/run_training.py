import argparse
import torch

from tokenizer.tokenizer import RAHLTokenizer
from neural_network.model import RAHLModel
from training.data_loader import load_code_files
from training.prepare_data import prepare_token_sequences
from training.dataset import RAHLDataset
from training.trainer import RAHLTrainer
from training.config import training_config


def run_training(data_directory):
    """Run RAHL Native AI training from programming files."""

    print("RAHL Native AI training starting...")

    documents = load_code_files(data_directory)

    print(f"Loaded {len(documents)} programming files.")

    tokenizer = RAHLTokenizer()

    raise RuntimeError(
        "Tokenizer training and vocabulary preparation "
        "must be completed before model training."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train RAHL Native AI."
    )

    parser.add_argument(
        "--data",
        required=True,
        help="Directory containing programming files."
    )

    args = parser.parse_args()

    run_training(args.data)
