def bytes_to_unicode():
    """
    Create a reversible mapping between bytes and Unicode characters.
    """

    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )

    unicode_values = byte_values.copy()
    extra = 0

    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            unicode_values.append(256 + extra)
            extra += 1

    return {
        byte: chr(unicode_value)
        for byte, unicode_value in zip(byte_values, unicode_values)
    }


BYTE_ENCODER = bytes_to_unicode()

BYTE_DECODER = {
    character: byte
    for byte, character in BYTE_ENCODER.items()
}


def encode_bytes(text: str) -> str:
    """Convert UTF-8 text into byte-level Unicode representation."""

    raw_bytes = text.encode("utf-8")

    return "".join(
        BYTE_ENCODER[byte]
        for byte in raw_bytes
    )


def decode_bytes(encoded_text: str) -> str:
    """Restore the original UTF-8 text."""

    raw_bytes = bytes(
        BYTE_DECODER[character]
        for character in encoded_text
    )

    return raw_bytes.decode("utf-8")
