import torch
from pathlib import Path


def save_checkpoint(model, optimizer, epoch, step, filepath):
    """Save RAHL's training progress."""

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "step": step
    }

    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, filepath, device="cpu"):
    """Restore a previously saved training checkpoint."""

    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {filepath}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "epoch": checkpoint["epoch"],
        "step": checkpoint["step"]
    }
