class TrainingConfig:

    EPOCHS = 3
    BATCH_SIZE = 4
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 0.01

    GRADIENT_CLIP = 1.0

    CHECKPOINT_DIR = "checkpoints"
    SAVE_INTERVAL = 500

    DEVICE = "cuda"

    LOG_INTERVAL = 10


training_config = TrainingConfig()
