import sqlite3
import hmac

from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel, Field

from api.config import settings
from api.database import get_db
from api.security import generate_api_key

router = APIRouter(prefix="/keys", tags=["API Keys"])


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@router.post("/create")
async def create_api_key(
    request: CreateKeyRequest,
    x_rahl_master_secret: str = Header(...)
):
    """Create a RAHL API key with master-secret authorization."""

    if not settings.MASTER_SECRET:
        raise HTTPException(
            status_code=503,
            detail="RAHL master secret is not configured."
        )

    if not hmac.compare_digest(
        x_rahl_master_secret,
        settings.MASTER_SECRET
    ):
        raise HTTPException(
            status_code=403,
            detail="Unauthorized."
        )

    try:
        api_key, key_digest = generate_api_key()

        with get_db() as connection:
            cursor = connection.execute(
                """
                INSERT INTO api_keys (name, key_digest)
                VALUES (?, ?)
                """,
                (request.name, key_digest)
            )

            key_id = cursor.lastrowid

        return {
            "id": key_id,
            "name": request.name,
            "api_key": api_key,
            "message": "Save this key securely. It will not be shown again."
        }

    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=500,
            detail="Could not register the API key."
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="API key generation is unavailable."
        )
