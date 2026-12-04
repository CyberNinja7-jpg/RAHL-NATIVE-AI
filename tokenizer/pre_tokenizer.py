import re


PATTERN = re.compile(
    r"\s+"
    r"|[^\W\d]\w*"
    r"|\d+(?:\.\d+)?"
    r"|[^\w\s]",
    re.UNICODE
)


def pre_tokenize(text: str) -> list[str]:
    """
    Split text into reversible pieces for BPE processing.
    Whitespace and punctuation are preserved.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    pieces = []
    last_position = 0

    for match in PATTERN.finditer(text):

        if match.start() > last_position:
            pieces.append(text[last_position:match.start()])

        pieces.append(match.group())
        last_position = match.end()

    if last_position < len(text):
        pieces.append(text[last_position:])

    return pieces
