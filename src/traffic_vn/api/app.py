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
  :root { --bg: #0f172a; --card: #1e293b; --fg: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; }
  body {
    margin: 0; font-family: ui-sans-serif, system-ui, sans-serif;
    background: var(--bg); color: var(--fg);
  }
  header {
    padding: 14px 24px; background: #020617; border-bottom: 1px solid #334155;
    display: flex; justify-content: space-between; align-items: center;
  }
  .grid {
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px; padding: 16px 24px;
  }
  @media (max-width: 900px) { .grid { grid-template-columns: repeat(2, 1fr); } }
  .card { background: var(--card); border: 1px solid #334155; border-radius: 10px; padding: 14px; }
  .kpi-val { font-size: 1.5rem; font-weight: 700; color: var(--accent); margin-top: 4px; }
  .kpi-lbl { font-size: 0.78rem; text-transform: uppercase; color: var(--muted); }
  .main { display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; padding: 0 24px 24px; }
  @media (max-width: 900px) { .main { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 8px; text-align: left; border-bottom: 1px solid #334155; }
  th { color: var(--muted); font-weight: 600; }
  img#hud {
    width: 100%; border-radius: 8px; background: #020617;
    min-height: 240px; object-fit: contain;
  }
  pre {
    background: #020617; padding: 10px; border-radius: 8px;
    overflow-x: auto; font-size: 0.8rem;
  }
</style>
</head>
<body>
<header>
  <div><strong>smart-traffic-vn</strong> · All-Nano Edge Analytics</div>
  <div id="profile-badge" style="color:#38bdf8;font-size:0.9rem;">connecting...</div>
</header>
<section class="grid">
  <div class="card"><div class="kpi-lbl">Effective FPS</div>
    <div class="kpi-val" id="k-fps">-</div></div>
  <div class="card"><div class="kpi-lbl">Latency P95 (ms)</div>
    <div class="kpi-val" id="k-p95">-</div></div>
  <div class="card"><div class="kpi-lbl">Active Tracks</div>
    <div class="kpi-val" id="k-trk">-</div></div>
  <div class="card"><div class="kpi-lbl">Confirmed Plates</div>
    <div class="kpi-val" id="k-plt">-</div></div>
  <div class="card"><div class="kpi-lbl">Violations</div>
    <div class="kpi-val" id="k-vio">-</div></div>
  <div class="card"><div class="kpi-lbl">Peak RSS / VRAM</div>
    <div class="kpi-val" id="k-mem">-</div></div>
</section>
<section class="main">
  <div class="card">
    <div class="kpi-lbl" style="margin-bottom:8px;">Live HUD Preview</div>
    <img id="hud" src="/api/v1/stream.mjpeg" alt="Live HUD frame waiting..." />
    <div class="kpi-lbl" style="margin:14px 0 6px;">Bidirectional Flow Totals</div>
    <pre id="flow-json">{}</pre>
  </div>
  <div class="card">
    <div class="kpi-lbl" style="margin-bottom:8px;">Confirmed VN Plates</div>
    <table>
      <thead><tr><th>Track</th><th>Plate</th><th>Conf</th><th>Votes</th></tr></thead>
      <tbody id="plates-body"></tbody>
    </table>
    <div class="kpi-lbl" style="margin:14px 0 8px;">Recent Violations</div>
    <table>
      <thead><tr><th>Type</th><th>Class</th><th>Plate</th><th>Speed</th></tr></thead>
      <tbody id="vio-body"></tbody>
    </table>
  </div>
</section>
<script>
async function refreshTables() {
  try {
    const [tel, fl, pl, vi] = await Promise.all([
      fetch('/api/v1/telemetry?limit=1').then(r => r.json()),
      fetch('/api/v1/flow?limit=20').then(r => r.json()),
      fetch('/api/v1/plates?limit=15').then(r => r.json()),
      fetch('/api/v1/violations?limit=15').then(r => r.json()),
    ]);
    if (tel.items && tel.items.length > 0) {
      const t = tel.items[0];
      const badge = t.profile_name + ' (' + t.backend + ')';
      document.getElementById('profile-badge').textContent = badge;
      document.getElementById('k-fps').textContent = t.effective_fps;
      document.getElementById('k-p95').textContent = t.latency_p95_ms;
      document.getElementById('k-trk').textContent = t.active_tracks;
      const platesTotal = pl.total != null ? pl.total : t.confirmed_plates;
      document.getElementById('k-plt').textContent = platesTotal;
      document.getElementById('k-vio').textContent = t.total_violations;
      const mem = Math.round(t.peak_rss_mb) + ' / ' + Math.round(t.peak_vram_mb) + ' MB';
      document.getElementById('k-mem').textContent = mem;
    } else if (pl.total != null) {
      document.getElementById('k-plt').textContent = pl.total;
    }
    document.getElementById('flow-json').textContent = JSON.stringify(fl.totals || {}, null, 2);
    document.getElementById('plates-body').innerHTML = (pl.items || []).map(p =>
      '<tr><td>#' + p.track_id + '</td><td><strong>' + p.plate_text +
      '</strong></td><td>' + p.conf.toFixed(2) + '</td><td>' + p.valid_votes + '</td></tr>'
    ).join('');
    document.getElementById('vio-body').innerHTML = (vi.items || []).map(v => {
      const spd = v.speed_kmh ? v.speed_kmh.toFixed(1) : '-';
      return '<tr><td>' + v.violation_type + '</td><td>' + v.class_name +
        '</td><td>' + (v.plate_text || '-') + '</td><td>' + spd + '</td></tr>';
    }).join('');
  } catch (e) {}
}
setInterval(refreshTables, 2000);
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
      const t = msg.telemetry;
      const badge = t.profile_name + ' (' + t.backend + ')';
      document.getElementById('profile-badge').textContent = badge;
      document.getElementById('k-fps').textContent = t.effective_fps;
      document.getElementById('k-p95').textContent = t.latency_p95_ms;
      document.getElementById('k-trk').textContent = t.active_tracks;
      document.getElementById('k-plt').textContent = t.confirmed_plates;
      document.getElementById('k-vio').textContent = t.total_violations;
      document.getElementById('k-mem').textContent =
        Math.round(t.peak_rss_mb) + ' / ' + Math.round(t.peak_vram_mb) + ' MB';
    }
    if (msg.flow_totals) {
      document.getElementById('flow-json').textContent = JSON.stringify(msg.flow_totals, null, 2);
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
