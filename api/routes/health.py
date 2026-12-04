from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    """Check whether the RAHL API is running."""

    return {
        "system": "RAHL Native AI",
        "status": "api_online",
        "version": "0.1.0"
    }
