"""
RAHL Native AI - Model Configuration
"""

class ModelConfig:

    # Tokenizer
    VOCAB_SIZE = 16000

    # Model architecture
    CONTEXT_LENGTH = 512
    EMBEDDING_DIM = 256
    NUM_HEADS = 8
    NUM_LAYERS = 6

    # Feed-forward network
    HIDDEN_DIM = 1024

    # Training
    DROPOUT = 0.1
    BATCH_SIZE = 4
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 0.01

    # Special settings
    USE_BIAS = False


config = ModelConfig()
