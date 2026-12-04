import torch

from training.config import training_config


def create_optimizer(model):
    """Create the optimizer for RAHL model training."""

    return torch.optim.AdamW(
        model.parameters(),
        lr=training_config.LEARNING_RATE,
        weight_decay=training_config.WEIGHT_DECAY
    )


def create_scheduler(optimizer, total_steps):
    """Create a learning-rate scheduler."""

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_steps)
    )
