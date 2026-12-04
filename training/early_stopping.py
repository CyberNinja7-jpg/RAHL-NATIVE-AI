class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience=3, min_delta=0.001):

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, validation_loss):

        if validation_loss < self.best_loss - self.min_delta:

            self.best_loss = validation_loss
            self.counter = 0
            self.should_stop = False

        else:

            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop
