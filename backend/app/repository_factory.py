from __future__ import annotations

from typing import Union

from app.config import Settings
from app.database import FraudRepository


def get_repository(settings: Settings) -> Union[FraudRepository, "PostgresFraudRepository"]:
    url = (settings.database_url or "").strip()
    if url.lower().startswith("postgres"):
        from app.database_postgres import PostgresFraudRepository

        return PostgresFraudRepository(url)
    return FraudRepository(settings.database_path)
