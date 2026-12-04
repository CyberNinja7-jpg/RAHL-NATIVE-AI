from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".cpp", ".c", ".h", ".cs",
    ".go", ".rs", ".php", ".rb", ".swift",
    ".kt", ".html", ".css", ".json", ".md"
}


def load_code_files(directory, max_file_size=1_000_000):
    """Load supported programming files from a dataset directory."""

    dataset_path = Path(directory)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}"
        )

    if not dataset_path.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {directory}"
        )

    documents = []

    for file_path in dataset_path.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if file_path.stat().st_size > max_file_size:
            continue

        try:
            content = file_path.read_text(
                encoding="utf-8"
            )

            if content.strip():
                documents.append(content)

        except UnicodeDecodeError:
            continue

    if not documents:
        raise ValueError(
            "No supported programming files were found."
        )

    return documents
