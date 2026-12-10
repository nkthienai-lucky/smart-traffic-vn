"""FastAPI REST/WebSocket server and Live HUD Dashboard backed by SQLite WAL."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.runtime.pipeline import LiveFrameHub
from traffic_vn.runtime.storage import SQLiteEventStore

_DASHBOARD_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>smart-traffic-vn — Edge Live Dashboard</title>
<style>
  :root { --bg: #020617; --card: #0f172a; --fg: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    font-family: ui-sans-serif, system-ui, sans-serif;
    background: var(--bg); color: var(--fg);
  }
  header {
    height: 44px; padding: 0 12px; background: var(--card); border-bottom: 1px solid #1e293b;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; overflow: hidden;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-size: 0.86rem; white-space: nowrap; }
  #profile-badge { color: var(--accent); font-size: 0.78rem; font-weight: 600; }
  .kpis { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }
  .chip {
    display: flex; align-items: baseline; gap: 5px; padding: 3px 8px;
    background: #1e293b; border: 1px solid #334155; border-radius: 999px; white-space: nowrap;
  }
  .chip-lbl {
    font-size: 0.66rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.02em;
  }
  .chip-val {
    font-size: 0.84rem; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums;
  }
  main {
    width: 100vw; height: calc(100vh - 44px); padding: 4px;
    display: flex; align-items: center; justify-content: center; background: var(--bg);
  }
  img#hud {
    width: 100%; height: 100%; object-fit: contain; border-radius: 6px; background: var(--bg);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <strong>smart-traffic-vn</strong>
    <span style="color:#475569;">·</span>
    <span style="color:#cbd5e1;">Detection &amp; Tracking</span>
    <span id="profile-badge">connecting...</span>
  </div>
  <div class="kpis">
    <div class="chip">
      <span class="chip-lbl">FPS</span><span class="chip-val" id="k-fps">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">P95</span><span class="chip-val" id="k-p95">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Tracks</span><span class="chip-val" id="k-trk">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Flow</span><span class="chip-val" id="k-flw">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Vio</span><span class="chip-val" id="k-vio">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Mem</span><span class="chip-val" id="k-mem">-</span>
    </div>
  </div>
</header>
<main>
  <img id="hud" src="/api/v1/stream.mjpeg" alt="Live HUD frame waiting..." />
</main>
<script>
function sumFlowTotals(totals) {
  let total = 0;
  for (const line of Object.values(totals || {})) {
    for (const dirMap of Object.values(line || {})) {
      for (const cnt of Object.values(dirMap || {})) {
        total += Number(cnt || 0);
      }
    }
  }
  return total;
}
let lastVramMb = 0;
function applyTelemetry(t) {
  if (!t) return;
  document.getElementById('profile-badge').textContent = t.profile_name + ' (' + t.backend + ')';
  document.getElementById('k-fps').textContent = t.effective_fps;
  document.getElementById('k-p95').textContent = t.latency_p95_ms + ' ms';
  document.getElementById('k-trk').textContent = t.active_tracks;
  document.getElementById('k-vio').textContent = t.total_violations;
  if (Number(t.peak_vram_mb || 0) > 0) lastVramMb = Number(t.peak_vram_mb);
  document.getElementById('k-mem').textContent =
    Math.round(t.peak_rss_mb) + ' / ' + Math.round(lastVramMb) + ' MB';
}
async function refreshTables() {
  try {
    const [tel, fl] = await Promise.all([
      fetch('/api/v1/telemetry?limit=1').then(r => r.json()),
      fetch('/api/v1/flow?limit=20').then(r => r.json()),
    ]);
    if (tel.items && tel.items.length > 0) {
      applyTelemetry(tel.items[0]);
    }
    document.getElementById('k-flw').textContent = sumFlowTotals(fl.totals);
  } catch (e) {}
}
setInterval(refreshTables, 1500);
refreshTables();
try {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/live?include_frame=0`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.frame_jpeg_b64) {
      document.getElementById('hud').src = 'data:image/jpeg;base64,' + msg.frame_jpeg_b64;
    }
    if (msg.telemetry) {
      applyTelemetry(msg.telemetry);
    }
    if (msg.flow_totals) {
      document.getElementById('k-flw').textContent = sumFlowTotals(msg.flow_totals);
    }
  };
} catch (e) {}
</script>
</body>
</html>
"""


def create_app(
    store: SQLiteEventStore,
    *,
    hub: LiveFrameHub | None = None,
    camera_id: str = "cam0",
    ws_poll_interval_sec: float = 0.25,
    ws_send_timeout_sec: float = 1.0,
    logger: StructuredLogger | None = None,
) -> FastAPI:
    """Build FastAPI REST + WebSocket application backed by SQLite WAL and LiveFrameHub."""
    log = logger or get_logger("traffic_api")
    frame_hub = hub if hub is not None else LiveFrameHub()
    app = FastAPI(title="smart-traffic-vn Edge API", version="0.1.0")

    def _db_error_response(exc: Exception) -> JSONResponse:
        log.warning(
            f"SQLite WAL query error: {exc}",
            cam_id=camera_id,
            error_code=ErrorCode.CV_API_001.value,
        )
        return JSONResponse(
            status_code=503,
            content={"error_code": ErrorCode.CV_API_001.value, "detail": str(exc)},
        )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/health", response_model=None)
    def health() -> dict[str, Any] | JSONResponse:
        try:
            mode = store.query_journal_mode()
            counts = store.row_counts()
            return {"status": "ok", "db_mode": mode, "camera_id": camera_id, "rows": counts}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/telemetry", response_model=None)
    def get_telemetry(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            return {"items": store.query_telemetry(limit=limit)}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/flow", response_model=None)
    def get_flow(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any] | JSONResponse:
        try:
            return store.query_flow(limit=limit)
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/plates", response_model=None)
    def get_plates(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any] | JSONResponse:
        try:
            total = int(store.row_counts().get("confirmed_plates", 0))
            return {"total": total, "items": store.query_plates(limit=limit)}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/violations", response_model=None)
    def get_violations(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            return {"items": store.query_violations(limit=limit)}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/global-tracks", response_model=None)
    def get_global_tracks(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            total = int(store.row_counts().get("global_tracks", 0))
            return {"total": total, "items": store.query_global_tracks(limit=limit)}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/plate-anomalies", response_model=None)
    def get_plate_anomalies(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            total = int(store.row_counts().get("plate_anomalies", 0))
            return {"total": total, "items": store.query_plate_anomalies(limit=limit)}
        except sqlite3.Error as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/stream.mjpeg")
    async def stream_mjpeg(
        max_frames: int | None = Query(default=None, ge=1, le=10000),
    ) -> StreamingResponse:
        async def _mjpeg_gen() -> AsyncIterator[bytes]:
            last_seq = 0
            sent = 0
            while max_frames is None or sent < max_frames:
                seq, jpg = await asyncio.to_thread(frame_hub.wait_for_jpeg, last_seq, 1.0)
                if seq > last_seq and jpg:
                    last_seq = seq
                    sent += 1
                    header = (
                        f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                    ).encode("ascii")
                    yield header + jpg + b"\r\n"

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.websocket("/ws/live")
    async def ws_live(
        websocket: WebSocket,
        include_frame: bool = Query(default=True),
    ) -> None:
        await websocket.accept()
        last_seq = -1
        try:
            while True:
                seq, payload = frame_hub.snapshot(include_frame=include_frame)
                if seq > last_seq and payload:
                    last_seq = seq
                    await asyncio.wait_for(
                        websocket.send_json(payload),
                        timeout=ws_send_timeout_sec,
                    )
                else:
                    # Emit DB snapshot cleanly when no hub frame pushed yet.
                    if last_seq < 0:
                        last_seq = 0
                        try:
                            tel_items = store.query_telemetry(limit=1)
                            init_msg = {
                                "seq": 0,
                                "telemetry": tel_items[0] if tel_items else None,
                                "flow_totals": store.query_flow(limit=10).get("totals", {}),
                                "frame_jpeg_b64": None,
                            }
                        except sqlite3.Error:
                            init_msg = {"seq": 0, "telemetry": None, "flow_totals": {}}
                        await asyncio.wait_for(
                            websocket.send_json(init_msg),
                            timeout=ws_send_timeout_sec,
                        )
                await asyncio.sleep(ws_poll_interval_sec)
        except (TimeoutError, WebSocketDisconnect, RuntimeError) as exc:
            if isinstance(exc, TimeoutError):
                log.warning(
                    "Slow WebSocket client dropped cleanly",
                    cam_id=camera_id,
                    error_code=ErrorCode.CV_API_001.value,
                )
            with contextlib.suppress(Exception):
                await websocket.close(code=1000)

    return app
