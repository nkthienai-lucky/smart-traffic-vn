"""Container/CLI entrypoint for launching the FastAPI observability & live HUD server."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import uvicorn

from traffic_vn.api.app import create_app
from traffic_vn.logging_utils import get_logger
from traffic_vn.runtime.storage import SQLiteEventStore


def _start_optional_pipeline(
    store: SQLiteEventStore,
    *,
    profile_path: str,
    source_uri: str,
    hub: Any,
    multi_hub: Any,
) -> threading.Thread | None:
    if not profile_path:
        return None
    cfg_path = Path(profile_path)
    if not cfg_path.is_file():
        return None

    log = get_logger("api_entrypoint")

    def _worker() -> None:
        try:
            from traffic_vn.runtime.backends import load_edge_profile
            from traffic_vn.runtime.multicam import (
                load_multicam_profile,
                run_multicam_edge_pipeline,
            )
            from traffic_vn.runtime.pipeline import run_edge_pipeline_on_source

            if "multicam" in cfg_path.stem.lower():
                mc_cfg = load_multicam_profile(cfg_path)
                run_multicam_edge_pipeline(
                    mc_cfg,
                    store=store,
                    multi_hub=multi_hub,
                    encode_hud_jpeg=True,
                    logger=log,
                )
            elif source_uri:
                edge_cfg = load_edge_profile(cfg_path)
                run_edge_pipeline_on_source(
                    edge_cfg,
                    source_uri,
                    store=store,
                    hub=hub,
                    encode_hud_jpeg=True,
                    logger=log,
                )
        except Exception as exc:  # pragma: no cover - defensive background guard
            log.warning(f"Background edge pipeline stopped: {exc}")

    thread = threading.Thread(target=_worker, name="traffic-vn-edge-worker", daemon=True)
    thread.start()
    return thread


def main() -> int:
    """Launch uvicorn serving the smart-traffic-vn FastAPI dashboard, health, and metrics."""
    host = os.environ.get("TRAFFIC_VN_HOST", "0.0.0.0")
    port = int(os.environ.get("TRAFFIC_VN_PORT", "8000"))
    db_path = Path(os.environ.get("TRAFFIC_VN_DB_PATH", "/app/runs/edge_events.sqlite"))
    camera_id = os.environ.get("TRAFFIC_VN_CAMERA_ID", "cam0")
    profile_path = os.environ.get("TRAFFIC_VN_PROFILE", "").strip()
    source_uri = os.environ.get("TRAFFIC_VN_SOURCE", "").strip()

    from traffic_vn.runtime.multicam import MultiCamFrameHub
    from traffic_vn.runtime.pipeline import LiveFrameHub

    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteEventStore(db_path)
    hub = LiveFrameHub()
    multi_hub = MultiCamFrameHub([]) if "multicam" in Path(profile_path).stem.lower() else None
    app = create_app(
        store,
        hub=hub,
        multi_hub=multi_hub,
        camera_id=camera_id,
    )
    _start_optional_pipeline(
        store,
        profile_path=profile_path,
        source_uri=source_uri,
        hub=hub,
        multi_hub=multi_hub,
    )
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
