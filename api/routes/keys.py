import sqlite3

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.database import get_db
from api.security import generate_api_key

router = APIRouter(prefix="/keys", tags=["API Keys"])


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@router.post("/create")
async def create_api_key(request: CreateKeyRequest):
    """Create and register a new RAHL API key."""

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

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )
