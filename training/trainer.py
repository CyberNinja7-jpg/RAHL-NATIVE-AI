import torch
from torch.utils.data import DataLoader

from training.config import training_config
from training.checkpoint import save_checkpoint
from training.optimizer import create_optimizer, create_scheduler
from training.evaluator import evaluate_model


class RAHLTrainer:
    """Train and evaluate the RAHL Native AI model."""

    def __init__(self, model, dataset, validation_dataset=None):

        if len(dataset) == 0:
            raise ValueError("Training dataset is empty.")

        if validation_dataset is not None and len(validation_dataset) == 0:
            raise ValueError("Validation dataset is empty.")

        self.device = torch.device(training_config.DEVICE)

        self.model = model.to(self.device)
        self.dataset = dataset
        self.validation_dataset = validation_dataset

        self.optimizer = create_optimizer(self.model)

        self.loader = DataLoader(
            dataset,
            batch_size=training_config.BATCH_SIZE,
            shuffle=True
        )

        total_steps = max(
            1,
            len(self.loader) * training_config.EPOCHS
        )

        self.scheduler = create_scheduler(
            self.optimizer,
            total_steps
        )

        self.step = 0

    def train(self):
        """Train RAHL and evaluate after each epoch."""

        for epoch in range(training_config.EPOCHS):

            self.model.train()
            total_loss = 0.0

            for input_ids, targets in self.loader:

                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(
                    input_ids,
                    targets=targets
                )

                loss = outputs["loss"]

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    training_config.GRADIENT_CLIP
                )

                self.optimizer.step()
                self.scheduler.step()

                self.step += 1
                total_loss += loss.item()

                if self.step % training_config.LOG_INTERVAL == 0:
                    print(
                        f"Epoch {epoch + 1} | "
                        f"Step {self.step} | "
                        f"Training Loss: {loss.item():.4f}"
                    )

                if self.step % training_config.SAVE_INTERVAL == 0:
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        epoch + 1,
                        self.step,
                        f"{training_config.CHECKPOINT_DIR}/latest.pt"
                    )

            average_loss = total_loss / len(self.loader)

            print(
                f"Epoch {epoch + 1} completed | "
                f"Average Training Loss: {average_loss:.4f}"
            )

            if self.validation_dataset is not None:

                validation_loss = evaluate_model(
                    self.model,
                    self.validation_dataset
                )

                print(
                    f"Epoch {epoch + 1} | "
                    f"Validation Loss: {validation_loss:.4f}"
                )

            save_checkpoint(
                self.model,
                self.optimizer,
                epoch + 1,
                self.step,
                f"{training_config.CHECKPOINT_DIR}/latest.pt"
            )

        print("RAHL training completed.")

        return self.model
