import os
from pathlib import Path


class Settings:
    """Central configuration for RAHL Native AI."""

    APP_NAME = "RAHL Native AI"
    APP_VERSION = "0.1.0"
    APP_DESCRIPTION = "Independent Artificial Intelligence Infrastructure"

    BASE_DIR = Path(__file__).resolve().parent.parent

    DATABASE_PATH = os.getenv(
        "RAHL_DATABASE_PATH",
        str(BASE_DIR / "rahl.db")
    )

    MASTER_SECRET = os.getenv("RAHL_MASTER_SECRET", "")

    DEBUG = os.getenv("RAHL_DEBUG", "false").lower() == "true"

    API_PREFIX = "/api/v1"


settings = Settings()
