import hashlib
import hmac
import secrets

from api.config import settings


KEY_PREFIX = "rahl_"


def generate_api_key() -> tuple[str, str]:
    """
    Generate a secure RAHL API key.

    Returns:
        A tuple containing the plaintext key and its HMAC digest.
    """
    if not settings.MASTER_SECRET:
        raise RuntimeError("RAHL_MASTER_SECRET is not configured.")

    random_part = secrets.token_urlsafe(32)
    api_key = f"{KEY_PREFIX}{random_part}"

    key_digest = hmac.new(
        settings.MASTER_SECRET.encode("utf-8"),
        api_key.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    return api_key, key_digest


def verify_api_key(api_key: str, stored_digest: str) -> bool:
    """
    Verify an API key against its stored HMAC digest.
    """
    if not settings.MASTER_SECRET:
        raise RuntimeError("RAHL_MASTER_SECRET is not configured.")

    if not api_key or not stored_digest:
        return False

    calculated_digest = hmac.new(
        settings.MASTER_SECRET.encode("utf-8"),
        api_key.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    return hmac.compare_digest(calculated_digest, stored_digest)
