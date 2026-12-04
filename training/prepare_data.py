def prepare_token_sequences(documents, tokenizer):
    """Convert programming documents into RAHL token sequences."""

    if not documents:
        raise ValueError("No training documents provided.")

    token_sequences = []

    for document in documents:

        if not isinstance(document, str):
            continue

        if not document.strip():
            continue

        token_ids = tokenizer.encode(
            document,
            code_mode=True
        )

        if len(token_ids) >= 2:
            token_sequences.append(token_ids)

    if not token_sequences:
        raise ValueError(
            "No valid token sequences were produced."
        )

    return token_sequences
