import uuid
from functools import lru_cache

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from api.database import get_db
from api.security import verify_api_key
from inference.engine import RAHLInference


router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: Optional[str] = None
    max_new_tokens: int = Field(default=100, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0, le=2.0)
    code_mode: bool = False


@lru_cache(maxsize=1)
def get_inference_engine():
    """Load RAHL's trained model once and reuse it."""

    try:
        return RAHLInference()

    except (FileNotFoundError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="RAHL model is not trained or available yet."
        )


async def authenticate_api_key(api_key: str):
    """Verify a RAHL API key and return its database ID."""

    with get_db() as connection:
        keys = connection.execute(
            """
            SELECT id, key_digest
            FROM api_keys
            WHERE is_active = 1
            """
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
    """Generate an AI response using RAHL Native AI."""

    api_key_id = await authenticate_api_key(x_rahl_api_key)

    conversation_id = request.conversation_id or str(uuid.uuid4())

    with get_db() as connection:

        conversation = connection.execute(
            """
            SELECT id
            FROM conversations
            WHERE id = ? AND api_key_id = ?
            """,
            (conversation_id, api_key_id)
        ).fetchone()

        if request.conversation_id and not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        if not conversation:
            connection.execute(
                """
                INSERT INTO conversations (id, api_key_id)
                VALUES (?, ?)
                """,
                (conversation_id, api_key_id)
            )

        connection.execute(
            """
            INSERT INTO messages (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, "user", request.message)
        )

    engine = get_inference_engine()

    try:
        response = engine.generate(
            prompt=request.message,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            code_mode=request.code_mode
        )

    except (ValueError, RuntimeError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"RAHL generation failed: {error}"
        )

    with get_db() as connection:
        connection.execute(
            """
            INSERT INTO messages (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, "assistant", response)
        )

    return {
        "system": "RAHL Native AI",
        "conversation_id": conversation_id,
        "response": response
    }
