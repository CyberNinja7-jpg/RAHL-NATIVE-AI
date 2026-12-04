from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import settings
from api.database import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage RAHL API startup and shutdown."""

    initialize_database()

    print("RAHL Native AI API initialized.")

    yield

    print("RAHL Native AI API shutting down.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan
)


@app.get("/")
async def root():
    return {
        "system": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "operational",
        "message": "Welcome to RAHL Native AI."
    }
