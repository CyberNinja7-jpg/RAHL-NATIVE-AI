import torch


class TrainingConfig:
    """Configuration for RAHL Native AI training."""

    EPOCHS = 3
    BATCH_SIZE = 4
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 0.01

    GRADIENT_CLIP = 1.0

    CHECKPOINT_DIR = "checkpoints"
    SAVE_INTERVAL = 500

    LOG_INTERVAL = 10

    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"


training_config = TrainingConfig()
