from __future__ import annotations

import logging
import os


def configure_logging() -> None:
    """Idempotent root logging for API, stream, and WebSocket paths."""
    level_name = (os.getenv("LOG_LEVEL") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    logging.getLogger().setLevel(level)
