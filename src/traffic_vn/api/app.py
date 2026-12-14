"""FastAPI REST/WebSocket server and Multi-Camera Live HUD Dashboard backed by SQLite WAL."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import os
import sqlite3
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

from fastapi import FastAPI, Path, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.runtime.pipeline import LiveFrameHub
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CalibrationValidateRequest,
    CameraCalibrationConfig,
    SpeedConfig,
)

if TYPE_CHECKING:
    from traffic_vn.runtime.multicam import MultiCamFrameHub

_DASHBOARD_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>smart-traffic-vn — Edge Live Dashboard</title>
<style>
  :root {
    --bg: #020617; --card: #0f172a; --fg: #f8fafc; --muted: #94a3b8;
    --accent: #38bdf8; --warn: #f59e0b; --danger: #ef4444; --ok: #22c55e;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    font-family: ui-sans-serif, system-ui, sans-serif;
    background: var(--bg); color: var(--fg);
  }
  header {
    height: 46px; padding: 0 12px; background: var(--card); border-bottom: 1px solid #1e293b;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; overflow-x: auto;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-size: 0.85rem; white-space: nowrap; }
  #profile-badge { color: var(--accent); font-size: 0.76rem; font-weight: 600; }
  .controls { display: flex; align-items: center; gap: 6px; }
  select, button {
    background: #1e293b; color: var(--fg); border: 1px solid #334155; border-radius: 6px;
    padding: 4px 8px; font-size: 0.78rem; cursor: pointer;
  }
  button.active { border-color: var(--accent); color: var(--accent); }
  .kpis { display: flex; align-items: center; gap: 5px; flex-wrap: nowrap; }
  .chip {
    display: flex; align-items: baseline; gap: 4px; padding: 3px 7px;
    background: #1e293b; border: 1px solid #334155; border-radius: 999px; white-space: nowrap;
  }
  .chip-lbl {
    font-size: 0.64rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.02em;
  }
  .chip-val {
    font-size: 0.82rem; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums;
  }
  .workspace {
    width: 100vw; height: calc(100vh - 46px); display: flex; background: var(--bg);
  }
  main {
    flex: 1 1 auto; min-width: 0; height: 100%; padding: 4px;
    display: flex; align-items: center; justify-content: center; background: var(--bg);
  }
  img#hud {
    width: 100%; height: 100%; object-fit: contain; border-radius: 6px; background: var(--bg);
  }
  aside#drawer {
    width: 390px; max-width: 42vw; height: 100%; background: var(--card);
    border-left: 1px solid #1e293b; display: none; flex-direction: column;
  }
  aside#drawer.open { display: flex; }
  .tabs {
    display: flex; gap: 4px; padding: 8px; border-bottom: 1px solid #1e293b; flex-wrap: wrap;
  }
  .tab-btn { font-size: 0.75rem; padding: 4px 8px; }
  .tab-btn.active { background: #0c4a6e; border-color: var(--accent); color: #e0f2fe; }
  .drawer-body {
    flex: 1 1 auto; overflow-y: auto; padding: 8px; font-size: 0.78rem;
  }
  table { width: 100%; border-collapse: collapse; }
  th, td {
    text-align: left; padding: 5px 6px; border-bottom: 1px solid #1e293b;
    font-variant-numeric: tabular-nums;
  }
  th { color: var(--muted); font-size: 0.7rem; text-transform: uppercase; }
  .badge {
    display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 0.7rem;
    font-weight: 600; background: #1e293b; color: var(--accent);
  }
  .badge-danger { background: rgba(239,68,68,0.18); color: #fca5a5; }
  .badge-ok { background: rgba(34,197,94,0.18); color: #86efac; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <strong>smart-traffic-vn</strong>
    <span style="color:#475569;">·</span>
    <span id="profile-badge">connecting...</span>
  </div>
  <div class="controls">
    <select id="cam-select" title="Camera / Mosaic">
      <option value="grid">Grid / Default</option>
    </select>
    <button id="btn-api-key" type="button" title="Đặt X-API-Key khi bật TRAFFIC_VN_API_KEY">
      API Key
    </button>
    <button id="btn-panels" type="button">Panels</button>
  </div>
  <div class="kpis">
    <div class="chip">
      <span class="chip-lbl">FPS</span><span class="chip-val" id="k-fps">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">P95</span><span class="chip-val" id="k-p95">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Trk</span><span class="chip-val" id="k-trk">-</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Flow</span><span class="chip-val" id="k-flw">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Plates</span><span class="chip-val" id="k-plates">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">G-IDs</span><span class="chip-val" id="k-gid">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Anom</span><span class="chip-val" id="k-anom">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Vio</span><span class="chip-val" id="k-vio">0</span>
    </div>
    <div class="chip">
      <span class="chip-lbl">Mem</span><span class="chip-val" id="k-mem">-</span>
    </div>
  </div>
</header>
<div class="workspace">
  <main>
    <img id="hud" alt="Live HUD frame waiting..." />
  </main>
  <aside id="drawer">
    <div class="tabs">
      <button class="tab-btn active" data-tab="plates">Plates</button>
      <button class="tab-btn" data-tab="global">Global Tracks</button>
      <button class="tab-btn" data-tab="anomalies">Anomalies</button>
      <button class="tab-btn" data-tab="violations">Violations</button>
    </div>
    <div class="drawer-body" id="drawer-content">Loading...</div>
  </aside>
</div>
<script>
let activeTab = 'plates';
let drawerOpen = false;
let lastVramMb = 0;
const API_KEY_STORAGE = 'traffic_vn_api_key';

function getApiKey() {
  try {
    return sessionStorage.getItem(API_KEY_STORAGE) || '';
  } catch (e) {
    return '';
  }
}

function apiFetch(url) {
  const key = getApiKey();
  const headers = key ? { 'X-API-Key': key } : {};
  return fetch(url, { headers });
}

function withApiKeyQuery(url) {
  const key = getApiKey();
  if (!key) return url;
  const sep = url.includes('?') ? '&' : '?';
  return url + sep + 'api_key=' + encodeURIComponent(key);
}

function updateApiKeyBtn() {
  const btn = document.getElementById('btn-api-key');
  if (btn) btn.classList.toggle('active', Boolean(getApiKey()));
}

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

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[c]));
}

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

async function initCameras() {
  try {
    const data = await apiFetch('/api/v1/cameras').then(r => r.json());
    const sel = document.getElementById('cam-select');
    sel.innerHTML = '';
    if (data.mode === 'multi' && (data.cameras || []).length > 0) {
      const optG = document.createElement('option');
      optG.value = 'grid';
      optG.textContent = 'Grid (' + data.cameras.length + ' cams)';
      sel.appendChild(optG);
      for (const cid of data.cameras) {
        const opt = document.createElement('option');
        opt.value = cid;
        opt.textContent = cid;
        sel.appendChild(opt);
      }
      document.getElementById('hud').src = withApiKeyQuery('/api/v1/grid.mjpeg');
    } else {
      const opt = document.createElement('option');
      opt.value = 'single';
      opt.textContent = (data.cameras && data.cameras[0]) || 'cam0';
      sel.appendChild(opt);
      document.getElementById('hud').src = withApiKeyQuery('/api/v1/stream.mjpeg');
    }
  } catch (e) {}
}

document.getElementById('cam-select').addEventListener('change', (ev) => {
  const val = ev.target.value;
  const img = document.getElementById('hud');
  if (val === 'grid') img.src = withApiKeyQuery('/api/v1/grid.mjpeg');
  else if (val === 'single') img.src = withApiKeyQuery('/api/v1/stream.mjpeg');
  else img.src = withApiKeyQuery('/api/v1/cameras/' + encodeURIComponent(val) + '/stream.mjpeg');
});

document.getElementById('btn-api-key').addEventListener('click', () => {
  const next = window.prompt('Nhập TRAFFIC_VN_API_KEY (để trống để xoá):', getApiKey());
  if (next === null) return;
  try {
    const clean = next.trim();
    if (clean) sessionStorage.setItem(API_KEY_STORAGE, clean);
    else sessionStorage.removeItem(API_KEY_STORAGE);
  } catch (e) {}
  updateApiKeyBtn();
  initCameras();
  refreshTables();
  connectLiveWs();
});

document.getElementById('btn-panels').addEventListener('click', () => {
  drawerOpen = !drawerOpen;
  document.getElementById('drawer').classList.toggle('open', drawerOpen);
  document.getElementById('btn-panels').classList.toggle('active', drawerOpen);
  if (drawerOpen) refreshTables();
});

for (const btn of document.querySelectorAll('.tab-btn')) {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    for (const b of document.querySelectorAll('.tab-btn')) {
      b.classList.toggle('active', b.dataset.tab === activeTab);
    }
    refreshTables();
  });
}

function renderDrawer(plates, globals, anomalies, violations) {
  const box = document.getElementById('drawer-content');
  if (activeTab === 'plates') {
    const rows = (plates.items || []).map(p =>
      `<tr><td>${esc(p.camera_id)}</td><td>#${esc(p.track_id)}</td>` +
      `<td><span class="badge badge-ok">${esc(p.plate_text)}</span></td>` +
      `<td>${Number(p.conf || 0).toFixed(2)}</td></tr>`
    ).join('');
    box.innerHTML =
      '<table><thead><tr><th>Cam</th><th>Trk</th><th>Plate</th><th>Conf</th></tr></thead>' +
      `<tbody>${rows || '<tr><td colspan="4">No confirmed plates yet</td></tr>'}</tbody></table>`;
  } else if (activeTab === 'global') {
    const rows = (globals.items || []).map(g => {
      const cams = (g.tracklets || [])
        .map(t => `${esc(t.camera_id)}#${esc(t.track_id)}`)
        .join(', ');
      return `<tr><td><span class="badge">${esc(g.global_id)}</span></td>` +
        `<td>${esc(g.class_name)}</td><td>${esc(g.plate_text || '-')}</td>` +
        `<td>${cams}</td></tr>`;
    }).join('');
    box.innerHTML =
      '<table><thead><tr><th>G-ID</th><th>Cls</th><th>Plate</th><th>Tracklets</th></tr></thead>' +
      `<tbody>${rows || '<tr><td colspan="4">No global tracks yet</td></tr>'}</tbody></table>`;
  } else if (activeTab === 'anomalies') {
    const rows = (anomalies.items || []).map(a =>
      `<tr><td><span class="badge badge-danger">${esc(a.plate_text)}</span></td>` +
      `<td>${esc(a.cam_a)}#${esc(a.track_a)} → ${esc(a.cam_b)}#${esc(a.track_b)}</td>` +
      `<td>${Number(a.visual_sim || 0).toFixed(2)}</td></tr>`
    ).join('');
    box.innerHTML = `<table><thead><tr><th>Plate</th><th>Conflict</th><th>Sim</th></tr></thead>` +
      `<tbody>${rows || '<tr><td colspan="3">No plate anomalies</td></tr>'}</tbody></table>`;
  } else {
    const rows = (violations.items || []).map(v =>
      `<tr><td>${esc(v.camera_id)}</td><td>#${esc(v.track_id)}</td>` +
      `<td><span class="badge badge-danger">${esc(v.violation_type)}</span></td>` +
      `<td>${esc(v.plate_text || '-')}</td></tr>`
    ).join('');
    box.innerHTML =
      '<table><thead><tr><th>Cam</th><th>Trk</th><th>Type</th><th>Plate</th></tr></thead>' +
      `<tbody>${rows || '<tr><td colspan="4">No violations</td></tr>'}</tbody></table>`;
  }
}

async function refreshTables() {
  try {
    const [tel, fl, plt, glb, anom, vio] = await Promise.all([
      apiFetch('/api/v1/telemetry?limit=1').then(r => r.json()),
      apiFetch('/api/v1/flow?limit=20').then(r => r.json()),
      apiFetch('/api/v1/plates?limit=50').then(r => r.json()),
      apiFetch('/api/v1/global-tracks?limit=50').then(r => r.json()),
      apiFetch('/api/v1/plate-anomalies?limit=50').then(r => r.json()),
      apiFetch('/api/v1/violations?limit=50').then(r => r.json()),
    ]);
    if (tel.items && tel.items.length > 0) applyTelemetry(tel.items[0]);
    document.getElementById('k-flw').textContent = sumFlowTotals(fl.totals);
    document.getElementById('k-plates').textContent = Number(plt.total || 0);
    document.getElementById('k-gid').textContent = Number(glb.total || 0);
    document.getElementById('k-anom').textContent = Number(anom.total || 0);
    if (drawerOpen) renderDrawer(plt, glb, anom, vio);
  } catch (e) {}
}

let activeWs = null;
function connectLiveWs() {
  try {
    if (activeWs) activeWs.close();
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = withApiKeyQuery(`${proto}//${location.host}/ws/live?include_frame=0`);
    const ws = new WebSocket(wsUrl);
    activeWs = ws;
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.telemetry) applyTelemetry(msg.telemetry);
      if (msg.flow_totals) {
        document.getElementById('k-flw').textContent = sumFlowTotals(msg.flow_totals);
      }
    };
  } catch (e) {}
}

updateApiKeyBtn();
initCameras();
setInterval(refreshTables, 1500);
refreshTables();
connectLiveWs();
</script>
</body>
</html>
"""


_CAM_ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"


def _extract_api_key(
    authorization: str | None,
    x_api_key: str | None,
    *,
    query_api_key: str | None = None,
) -> str | None:
    if x_api_key is not None and x_api_key != "":
        return x_api_key
    if authorization is not None:
        scheme, _, token = authorization.strip().partition(" ")
        if scheme.lower() == "bearer" and token:
            return token.strip()
    if query_api_key is not None and query_api_key != "":
        return query_api_key
    return None


def _is_valid_api_key(candidate: str | None, expected: str) -> bool:
    if candidate is None:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _resolve_allowed_origins(allowed_origins: Sequence[str] | None) -> list[str]:
    if allowed_origins is None:
        raw_env = os.environ.get("TRAFFIC_VN_ALLOWED_ORIGINS", "")
        return [origin.strip() for origin in raw_env.split(",") if origin.strip()]
    return [origin.strip() for origin in allowed_origins if origin.strip()]


def _count_table(store: SQLiteEventStore, table: str) -> int:
    count_fn = getattr(store, "count_table", None)
    if callable(count_fn):
        return int(count_fn(table))
    return int(store.row_counts().get(table, 0))


class _SecurityAndAuthMiddleware:
    """ASGI middleware enforcing optional /api/v1/* API key auth and HTTP security headers."""

    def __init__(self, app: Any, *, api_key: str) -> None:
        self.app = app
        self._api_key = api_key

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        if self._api_key and method != "OPTIONS" and path.startswith("/api/v1/"):
            raw_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", ())
            }
            qs = parse_qs(bytes(scope.get("query_string", b"")).decode("latin-1"))
            query_key_list = qs.get("api_key", [])
            query_api_key = (
                query_key_list[0] if (query_key_list and path.endswith(".mjpeg")) else None
            )
            candidate = _extract_api_key(
                raw_headers.get("authorization"),
                raw_headers.get("x-api-key"),
                query_api_key=query_api_key,
            )
            if not _is_valid_api_key(candidate, self._api_key):
                resp = JSONResponse(
                    status_code=401,
                    content={
                        "error_code": ErrorCode.CV_API_001.value,
                        "detail": "Unauthorized",
                    },
                    headers={"WWW-Authenticate": "Bearer"},
                )
                resp.headers["X-Content-Type-Options"] = "nosniff"
                resp.headers["X-Frame-Options"] = "DENY"
                resp.headers["Referrer-Policy"] = "no-referrer"
                await resp(scope, receive, send)
                return

        async def _send_with_security_headers(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                existing_keys = {k.lower() for k, _ in headers}
                for key, val in (
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                ):
                    if key not in existing_keys:
                        headers.append((key, val))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, _send_with_security_headers)


def _make_mjpeg_stream(
    frame_hub: LiveFrameHub,
    max_frames: int | None,
    *,
    request: Request,
    poll_interval_sec: float = 0.03,
    shutdown_event: asyncio.Event | None = None,
    on_close: Callable[[], None] | None = None,
) -> StreamingResponse:
    async def _mjpeg_gen() -> AsyncIterator[bytes]:
        try:
            last_seq = 0
            sent = 0
            while max_frames is None or sent < max_frames:
                if (shutdown_event is not None and shutdown_event.is_set()) or (
                    await request.is_disconnected()
                ):
                    break
                get_if_newer = getattr(frame_hub, "get_jpeg_if_newer", None)
                raw_res: tuple[int, bytes | None] = (
                    get_if_newer(last_seq)
                    if callable(get_if_newer)
                    else frame_hub.wait_for_jpeg(last_seq, 0.0)
                )
                seq, jpg = raw_res
                if seq > last_seq and jpg:
                    last_seq = seq
                    sent += 1
                    header = (
                        f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                    ).encode("ascii")
                    yield header + jpg + b"\r\n"
                    if max_frames is not None and sent >= max_frames:
                        break
                    await asyncio.sleep(0)
                else:
                    await asyncio.sleep(poll_interval_sec)
        finally:
            if on_close is not None:
                on_close()

    return StreamingResponse(
        _mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        background=BackgroundTask(on_close) if on_close is not None else None,
    )


def create_app(
    store: SQLiteEventStore,
    *,
    hub: LiveFrameHub | None = None,
    multi_hub: MultiCamFrameHub | None = None,
    camera_id: str = "cam0",
    ws_poll_interval_sec: float = 0.25,
    ws_send_timeout_sec: float = 1.0,
    logger: StructuredLogger | None = None,
    api_key: str | None = None,
    allowed_origins: Sequence[str] | None = None,
    max_mjpeg_clients: int = 16,
    max_ws_clients: int = 32,
) -> FastAPI:
    """Build FastAPI REST + WebSocket application backed by SQLite WAL and LiveFrameHub."""
    log = logger or get_logger("traffic_api")
    frame_hub = hub if hub is not None else LiveFrameHub()
    resolved_api_key = (
        os.environ.get("TRAFFIC_VN_API_KEY", "") if api_key is None else api_key
    ).strip()
    resolved_origins = _resolve_allowed_origins(allowed_origins)

    mjpeg_lock = threading.Lock()
    active_mjpeg_clients = 0
    ws_lock = threading.Lock()
    active_ws_clients = 0
    shutdown_event = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            shutdown_event.set()

    app = FastAPI(title="smart-traffic-vn Edge API", version="0.2.0", lifespan=_lifespan)
    app.state.shutdown_event = shutdown_event

    app.add_middleware(_SecurityAndAuthMiddleware, api_key=resolved_api_key)

    if resolved_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "X-API-Key", "Content-Type"],
        )

    def _open_mjpeg_response(
        request: Request,
        target_hub: LiveFrameHub,
        max_frames: int | None,
    ) -> Response:
        nonlocal active_mjpeg_clients
        with mjpeg_lock:
            if active_mjpeg_clients >= max_mjpeg_clients:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error_code": ErrorCode.CV_API_001.value,
                        "detail": "Too many active MJPEG streams",
                    },
                )
            active_mjpeg_clients += 1

        if hasattr(target_hub, "add_viewer"):
            target_hub.add_viewer()
        released = False

        def _release_once() -> None:
            nonlocal released, active_mjpeg_clients
            with mjpeg_lock:
                if not released:
                    released = True
                    active_mjpeg_clients = max(0, active_mjpeg_clients - 1)
                    if hasattr(target_hub, "remove_viewer"):
                        target_hub.remove_viewer()

        try:
            return _make_mjpeg_stream(
                target_hub,
                max_frames,
                request=request,
                shutdown_event=shutdown_event,
                on_close=_release_once,
            )
        except Exception:
            _release_once()
            raise

    def _db_error_response(exc: Exception) -> JSONResponse:
        log.error(
            f"SQLite WAL query error: {exc}",
            cam_id=camera_id,
            error_code=ErrorCode.CV_API_001.value,
        )
        return JSONResponse(
            status_code=503,
            content={
                "error_code": ErrorCode.CV_API_001.value,
                "detail": "Database operation failed",
            },
        )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/health", response_model=None)
    def health() -> dict[str, Any]:
        try:
            mode = store.query_journal_mode()
            counts = store.row_counts()
            return {"status": "ok", "db_mode": mode, "camera_id": camera_id, "rows": counts}
        except (sqlite3.Error, AppError):
            return {"status": "ok", "db_mode": "unavailable", "camera_id": camera_id, "rows": {}}

    @app.get("/ready", response_model=None)
    def ready() -> dict[str, Any] | JSONResponse:
        if shutdown_event.is_set():
            return JSONResponse(
                status_code=503,
                content={"status": "shutting_down", "camera_id": camera_id},
            )
        try:
            mode = store.query_journal_mode()
            counts = store.row_counts()
            latest_tel = store.query_telemetry(limit=1)
            return {
                "status": "ready",
                "db_mode": mode,
                "has_telemetry": len(latest_tel) > 0,
                "camera_id": camera_id,
                "rows": counts,
            }
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/metrics")
    def metrics() -> Response:
        with mjpeg_lock:
            cur_mjpeg = active_mjpeg_clients
        with ws_lock:
            cur_ws = active_ws_clients

        latest_fps = 0.0
        vram_mb = 0.0
        rss_mb = 0.0
        flow_total = 0
        plates_total = 0
        violations_total = 0
        global_tracks_total = 0
        up_val = 1

        try:
            tel = store.query_telemetry(limit=1)
            if tel:
                latest_fps = float(tel[0].get("effective_fps", 0.0) or 0.0)
                vram_mb = float(tel[0].get("peak_vram_mb", 0.0) or 0.0)
                rss_mb = float(tel[0].get("peak_rss_mb", 0.0) or 0.0)
            flow_total = _count_table(store, "flow_events")
            plates_total = _count_table(store, "confirmed_plates")
            violations_total = _count_table(store, "violations")
            global_tracks_total = _count_table(store, "global_tracks")
        except (sqlite3.Error, AppError):
            up_val = 0

        lines = [
            "# HELP traffic_vn_up Service SQLite WAL availability (1=up, 0=degraded).",
            "# TYPE traffic_vn_up gauge",
            f"traffic_vn_up {up_val}",
            "# HELP traffic_vn_active_mjpeg_streams Active MJPEG client streams.",
            "# TYPE traffic_vn_active_mjpeg_streams gauge",
            f"traffic_vn_active_mjpeg_streams {cur_mjpeg}",
            "# HELP traffic_vn_active_ws_connections Active WebSocket live clients.",
            "# TYPE traffic_vn_active_ws_connections gauge",
            f"traffic_vn_active_ws_connections {cur_ws}",
            "# HELP traffic_vn_latest_fps Latest recorded pipeline effective FPS.",
            "# TYPE traffic_vn_latest_fps gauge",
            f"traffic_vn_latest_fps {latest_fps:.4f}",
            "# HELP traffic_vn_vram_mb Latest recorded peak GPU VRAM usage (MiB).",
            "# TYPE traffic_vn_vram_mb gauge",
            f"traffic_vn_vram_mb {vram_mb:.4f}",
            "# HELP traffic_vn_rss_mb Latest recorded peak process RSS usage (MiB).",
            "# TYPE traffic_vn_rss_mb gauge",
            f"traffic_vn_rss_mb {rss_mb:.4f}",
            "# HELP traffic_vn_flow_total Recorded vehicle flow events in SQLite WAL.",
            "# TYPE traffic_vn_flow_total gauge",
            f"traffic_vn_flow_total {flow_total}",
            "# HELP traffic_vn_plates_total Recorded confirmed license plates in SQLite WAL.",
            "# TYPE traffic_vn_plates_total gauge",
            f"traffic_vn_plates_total {plates_total}",
            "# HELP traffic_vn_violations_total Recorded traffic violations in SQLite WAL.",
            "# TYPE traffic_vn_violations_total gauge",
            f"traffic_vn_violations_total {violations_total}",
            "# HELP traffic_vn_global_tracks_total Recorded MTMC global tracks in SQLite WAL.",
            "# TYPE traffic_vn_global_tracks_total gauge",
            f"traffic_vn_global_tracks_total {global_tracks_total}",
        ]
        return Response(
            content="\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/v1/cameras")
    def get_cameras() -> dict[str, Any]:
        if multi_hub is not None:
            cams = multi_hub.camera_ids()
            return {"mode": "multi", "cameras": cams, "grid_url": "/api/v1/grid.mjpeg"}
        return {"mode": "single", "cameras": [camera_id], "grid_url": "/api/v1/stream.mjpeg"}

    @app.get("/api/v1/telemetry", response_model=None)
    def get_telemetry(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            return {"items": store.query_telemetry(limit=limit)}
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/flow", response_model=None)
    def get_flow(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any] | JSONResponse:
        try:
            return store.query_flow(limit=limit)
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/plates", response_model=None)
    def get_plates(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any] | JSONResponse:
        try:
            total = _count_table(store, "confirmed_plates")
            return {"total": total, "items": store.query_plates(limit=limit)}
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/violations", response_model=None)
    def get_violations(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            return {"items": store.query_violations(limit=limit)}
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/global-tracks", response_model=None)
    def get_global_tracks(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            total = _count_table(store, "global_tracks")
            return {"total": total, "items": store.query_global_tracks(limit=limit)}
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.get("/api/v1/plate-anomalies", response_model=None)
    def get_plate_anomalies(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any] | JSONResponse:
        try:
            total = _count_table(store, "plate_anomalies")
            return {"total": total, "items": store.query_plate_anomalies(limit=limit)}
        except (sqlite3.Error, AppError) as exc:
            return _db_error_response(exc)

    @app.post("/api/v1/calibration/validate", response_model=None)
    def validate_calibration(req: CalibrationValidateRequest) -> dict[str, Any] | JSONResponse:
        fw, fh = int(req.image_wh[0]), int(req.image_wh[1])
        cfg = CameraCalibrationConfig(
            camera_id="calib_preview",
            reference_width=fw,
            reference_height=fh,
            correspondences=req.points,
            speed=SpeedConfig(max_meters_per_pixel=req.max_meters_per_pixel),
        )
        try:
            proj = HomographyProjector(cfg, frame_width=fw, frame_height=fh)
        except AppError as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "valid": False,
                    "error_code": exc.code.value,
                    "detail": exc.message,
                    "context": exc.details,
                },
            )
        sample_mpp = {
            "top": proj.local_meters_per_pixel(0.5 * fw, 0.30 * fh),
            "mid": proj.local_meters_per_pixel(0.5 * fw, 0.55 * fh),
            "bottom": proj.local_meters_per_pixel(0.5 * fw, 0.85 * fh),
        }
        return {
            "valid": True,
            "cond_norm": round(proj.cond_norm, 4),
            "reproj_rmse_m": round(proj.reproj_rmse_m, 4),
            "max_meters_per_pixel": req.max_meters_per_pixel,
            "sample_mpp": sample_mpp,
        }

    @app.get("/api/v1/stream.mjpeg", response_model=None)
    async def stream_mjpeg(
        request: Request,
        max_frames: int | None = Query(default=None, ge=1, le=10000),
    ) -> Response:
        target = multi_hub.get_grid_hub() if multi_hub is not None else frame_hub
        return _open_mjpeg_response(request, target, max_frames)

    @app.get("/api/v1/grid.mjpeg", response_model=None)
    async def stream_grid_mjpeg(
        request: Request,
        max_frames: int | None = Query(default=None, ge=1, le=10000),
    ) -> Response:
        target = multi_hub.get_grid_hub() if multi_hub is not None else frame_hub
        return _open_mjpeg_response(request, target, max_frames)

    @app.get("/api/v1/cameras/{cam_id}/stream.mjpeg", response_model=None)
    async def stream_cam_mjpeg(
        request: Request,
        cam_id: str = Path(..., pattern=_CAM_ID_PATTERN),
        max_frames: int | None = Query(default=None, ge=1, le=10000),
    ) -> Response:
        if multi_hub is not None:
            cam_hub = multi_hub.get_hub(cam_id)
            if cam_hub is None:
                return JSONResponse(status_code=404, content={"detail": "Unknown camera"})
            return _open_mjpeg_response(request, cam_hub, max_frames)
        if cam_id == camera_id:
            return _open_mjpeg_response(request, frame_hub, max_frames)
        return JSONResponse(status_code=404, content={"detail": "Unknown camera"})

    @app.websocket("/ws/live")
    async def ws_live(
        websocket: WebSocket,
        include_frame: bool = Query(default=True),
    ) -> None:
        nonlocal active_ws_clients
        origin = websocket.headers.get("origin")
        if (
            resolved_origins
            and origin is not None
            and "*" not in resolved_origins
            and origin not in resolved_origins
        ):
            await websocket.close(code=4403)
            return

        if resolved_api_key:
            candidate = _extract_api_key(
                websocket.headers.get("authorization"),
                websocket.headers.get("x-api-key"),
                query_api_key=websocket.query_params.get("api_key"),
            )
            if not _is_valid_api_key(candidate, resolved_api_key):
                await websocket.close(code=4401)
                return

        ws_acquired = False
        with ws_lock:
            if active_ws_clients < max_ws_clients:
                active_ws_clients += 1
                ws_acquired = True
        if not ws_acquired:
            await websocket.close(code=1013)
            return

        target_hub = multi_hub.get_grid_hub() if multi_hub is not None else frame_hub
        viewer_added = False
        try:
            await websocket.accept()
            if hasattr(target_hub, "add_viewer"):
                target_hub.add_viewer()
                viewer_added = True
            last_seq = -1
            try:
                while not shutdown_event.is_set():
                    seq, payload = target_hub.snapshot(include_frame=include_frame)
                    if seq > last_seq and payload:
                        last_seq = seq
                        await asyncio.wait_for(
                            websocket.send_json(payload),
                            timeout=ws_send_timeout_sec,
                        )
                    else:
                        if last_seq < 0:
                            last_seq = 0
                            try:
                                tel_items = await asyncio.to_thread(store.query_telemetry, limit=1)
                                flow_data = await asyncio.to_thread(store.query_flow, limit=10)
                                init_msg = {
                                    "seq": 0,
                                    "telemetry": tel_items[0] if tel_items else None,
                                    "flow_totals": flow_data.get("totals", {}),
                                    "frame_jpeg_b64": None,
                                }
                            except (sqlite3.Error, AppError):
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
        finally:
            if viewer_added and hasattr(target_hub, "remove_viewer"):
                target_hub.remove_viewer()
            with ws_lock:
                active_ws_clients = max(0, active_ws_clients - 1)

    return app
