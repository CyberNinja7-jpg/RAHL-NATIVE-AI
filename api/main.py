from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import settings
from api.database import initialize_database
from api.routes import health, keys, chat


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


app.include_router(
    health.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    keys.router,
    prefix=settings.API_PREFIX
)

app.include_router(
    chat.router,
    prefix=settings.API_PREFIX
)


@app.get("/")
async def root():
    return {
        "system": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "api_online",
        "message": "RAHL Native AI API is running."
    }
