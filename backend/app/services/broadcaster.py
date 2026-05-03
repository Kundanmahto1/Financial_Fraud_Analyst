from __future__ import annotations

import json
from typing import Any

from fastapi import WebSocket


class ConnectionManager:
    def __init__(self) -> None:
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self.active_connections.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self.active_connections:
            return

        encoded = json.dumps(message)
        stale: list[WebSocket] = []
        for websocket in list(self.active_connections):
            try:
                await websocket.send_text(encoded)
            except Exception:
                stale.append(websocket)

        for websocket in stale:
            self.disconnect(websocket)

