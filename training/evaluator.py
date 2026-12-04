import torch
from torch.utils.data import DataLoader

from training.config import training_config


def evaluate_model(model, validation_dataset):
    """
    Evaluate RAHL using validation data.

    This function does not update model weights.
    """

    if len(validation_dataset) == 0:
        raise ValueError("Validation dataset is empty.")

    device = torch.device(training_config.DEVICE)

    loader = DataLoader(
        validation_dataset,
        batch_size=training_config.BATCH_SIZE,
        shuffle=False
    )

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:
        with torch.no_grad():

            for input_ids, targets in loader:

                input_ids = input_ids.to(device)
                targets = targets.to(device)

                outputs = model(
                    input_ids,
                    targets=targets
                )

                loss = outputs["loss"]

                valid_tokens = (targets != -100).sum().item()

                if valid_tokens > 0:
                    total_loss += loss.item() * valid_tokens
                    total_tokens += valid_tokens

    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Validation dataset contains no valid tokens.")

    return total_loss / total_tokens
