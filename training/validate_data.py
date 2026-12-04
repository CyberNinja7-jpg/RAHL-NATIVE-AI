import hashlib


def validate_documents(documents, max_characters=1_000_000):
    """Validate and clean RAHL training documents."""

    if not isinstance(documents, list):
        raise TypeError("Documents must be provided as a list.")

    valid_documents = []
    seen_hashes = set()

    report = {
        "total": len(documents),
        "accepted": 0,
        "empty": 0,
        "invalid": 0,
        "duplicates": 0,
        "too_large": 0
    }

    for document in documents:

        if not isinstance(document, str):
            report["invalid"] += 1
            continue

        if not document.strip():
            report["empty"] += 1
            continue

        if len(document) > max_characters:
            report["too_large"] += 1
            continue

        document_hash = hashlib.sha256(
            document.encode("utf-8")
        ).hexdigest()

        if document_hash in seen_hashes:
            report["duplicates"] += 1
            continue

        seen_hashes.add(document_hash)
        valid_documents.append(document)

    report["accepted"] = len(valid_documents)

    return valid_documents, report
