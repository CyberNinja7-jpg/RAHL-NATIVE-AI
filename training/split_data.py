import hashlib
from pathlib import Path


def split_dataset(
    documents,
    processed_dir="datasets/processed/python",
    validation_dir="datasets/validation/python",
    validation_ratio=0.1
):
    """Split documents into training and validation datasets."""

    if len(documents) < 2:
        raise ValueError("At least two documents are required.")

    if not 0 < validation_ratio < 1:
        raise ValueError(
            "Validation ratio must be between 0 and 1."
        )

    processed_path = Path(processed_dir)
    validation_path = Path(validation_dir)

    processed_path.mkdir(parents=True, exist_ok=True)
    validation_path.mkdir(parents=True, exist_ok=True)

    training_documents = []
    validation_documents = []

    for document in documents:

        if not isinstance(document, str) or not document.strip():
            continue

        digest = hashlib.sha256(
            document.encode("utf-8")
        ).hexdigest()

        bucket = int(digest[:8], 16) / 0xFFFFFFFF

        if bucket < validation_ratio:
            validation_documents.append((digest, document))
        else:
            training_documents.append((digest, document))

    if len(training_documents) < 1 or len(validation_documents) < 1:
        raise ValueError(
            "Could not create both datasets. "
            "Provide more diverse programming documents."
        )

    for digest, document in training_documents:
        filepath = processed_path / f"{digest}.py"

        if not filepath.exists():
            filepath.write_text(
                document,
                encoding="utf-8"
            )

    for digest, document in validation_documents:
        filepath = validation_path / f"{digest}.py"

        if not filepath.exists():
            filepath.write_text(
                document,
                encoding="utf-8"
            )

    return {
        "training_documents": len(training_documents),
        "validation_documents": len(validation_documents)
    }
