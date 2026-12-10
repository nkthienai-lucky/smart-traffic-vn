"""FastAPI REST & non-blocking WebSocket dashboard for smart-traffic-vn."""

from __future__ import annotations

from traffic_vn.api.app import create_app

__all__ = ["create_app"]
