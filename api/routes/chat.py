from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from api.database import get_db
from api.security import verify_api_key

router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: Optional[str] = None


async def authenticate_api_key(api_key: str):
    """Verify a RAHL API key and return its database ID."""

    with get_db() as connection:
        keys = connection.execute(
            "SELECT id, key_digest FROM api_keys WHERE is_active = 1"
        ).fetchall()

    for key in keys:
        if verify_api_key(api_key, key["key_digest"]):
            return key["id"]

    raise HTTPException(
        status_code=401,
        detail="Invalid or inactive RAHL API key."
    )


@router.post("")
async def chat(
    request: ChatRequest,
    x_rahl_api_key: str = Header(...)
):
    """Receive an authenticated message for RAHL Native AI."""

    await authenticate_api_key(x_rahl_api_key)

    raise HTTPException(
        status_code=503,
        detail="RAHL intelligence engine is not connected yet."
    )
