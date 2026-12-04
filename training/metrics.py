class TrainingMetrics:
    """Track RAHL Native AI training performance."""

    def __init__(self):
        self.training_losses = []
        self.validation_losses = []

    def record_training_loss(self, loss):
        self.training_losses.append(float(loss))

    def record_validation_loss(self, loss):
        self.validation_losses.append(float(loss))

    def get_latest_metrics(self):
        return {
            "training_loss": (
                self.training_losses[-1]
                if self.training_losses else None
            ),
            "validation_loss": (
                self.validation_losses[-1]
                if self.validation_losses else None
            )
        }

    def get_history(self):
        return {
            "training_losses": self.training_losses,
            "validation_losses": self.validation_losses
        }

    def reset(self):
        self.training_losses.clear()
        self.validation_losses.clear()
