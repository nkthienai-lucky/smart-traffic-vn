"""FastAPI REST/WebSocket server and Multi-Camera Live HUD Dashboard backed by SQLite WAL."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import importlib
import importlib.util
import os
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, MutableMapping, Sequence
from pathlib import Path as FsPath
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

from cv_edge_sdk.observability.prometheus import PrometheusMetricsBuilder
from fastapi import FastAPI, Path, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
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

_ORJSON: Any = (
    importlib.import_module("orjson") if importlib.util.find_spec("orjson") is not None else None
)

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
  #video-grid {
    width: 100%; height: 100%; display: none; gap: 4px;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    grid-auto-rows: minmax(0, 1fr);
    background: var(--bg);
  }
  #video-grid.single {
    grid-template-columns: minmax(0, 1fr);
  }
  #video-grid.cols-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  #video-grid.cols-4 {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }
  .cam-tile {
    position: relative; width: 100%; height: 100%; min-width: 0; min-height: 0;
    background: #000; border: 1px solid #1e293b; border-radius: 6px; overflow: hidden;
  }
  .cam-tile video {
    width: 100%; height: 100%; object-fit: contain; display: block; background: #000;
  }
  .cam-tile canvas {
    position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none;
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
    <span id="page-controls" style="display:none; align-items:center; gap:4px;">
      <select id="page-size" title="Số cam / trang">
        <option value="4">2×2 (4)</option>
        <option value="9">3×3 (9)</option>
        <option value="16">4×4 (16)</option>
      </select>
      <button id="btn-prev" type="button" title="Trang trước">◀</button>
      <span id="page-info" style="font-size:0.74rem; color:#94a3b8; white-space:nowrap;">1/1</span>
      <button id="btn-next" type="button" title="Trang sau">▶</button>
    </span>
    <button id="btn-mode" type="button" title="Chuyển chế độ Video Plane Canvas 30FPS / MJPEG">
      Canvas 30FPS
    </button>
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
      <span class="chip-lbl">G-IDs</span><span class="chip-val" id="k-gid">0</span>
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
    <div id="video-grid"></div>
  </main>
  <aside id="drawer">
    <div class="tabs">
      <button class="tab-btn active" data-tab="global">Global Tracks</button>
      <button class="tab-btn" data-tab="violations">Violations</button>
    </div>
    <div class="drawer-body" id="drawer-content">Loading...</div>
  </aside>
</div>
<script>
let activeTab = 'global';
let drawerOpen = false;
let lastVramMb = 0;
let camMode = 'single';
let camList = [];
let videoUrls = {};
let cameraLines = {};
let renderMode = 'mjpeg';
let pageSize = 4;
let pageIdx = 0;
let latestOverlay = null;
let overlayRing = {};
let latestClipT = {};
let lastSyncByCam = {};
let lastTelDomMs = 0;
let lastFlowDomMs = 0;
const tileNodes = {};
let tileIsGrid = null;
const CLASS_COLORS = {
  0: '#3cd76e',
  1: '#28afff',
  2: '#e65adc',
  3: '#ff9b00',
  4: '#facc15',
  5: '#f87171',
};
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

function updateModeBtn() {
  const btn = document.getElementById('btn-mode');
  if (!btn) return;
  const hasVideos = Object.keys(videoUrls || {}).length > 0;
  btn.style.display = hasVideos ? '' : 'none';
  btn.textContent = renderMode === 'canvas' ? 'Canvas 30FPS' : 'MJPEG';
  btn.classList.toggle('active', renderMode === 'canvas');
}

function clearVideoGrid() {
  const grid = document.getElementById('video-grid');
  for (const cid of Object.keys(tileNodes)) {
    const entry = tileNodes[cid];
    if (entry) {
      entry.active = false;
      if (entry.ro) {
        try { entry.ro.disconnect(); } catch (e) {}
      }
      if (entry.video) {
        try { entry.video.pause(); } catch (e) {}
        entry.video.removeAttribute('src');
        entry.video.load();
      }
    }
    delete tileNodes[cid];
  }
  grid.innerHTML = '';
}

function attachTileObserver(node) {
  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(() => {
      const cw = node.canvas.clientWidth | 0;
      const ch = node.canvas.clientHeight | 0;
      if (cw > 0 && ch > 0 && (node.canvas.width !== cw || node.canvas.height !== ch)) {
        node.canvas.width = cw;
        node.canvas.height = ch;
      }
    });
    ro.observe(node.canvas);
    node.ro = ro;
  }
}

function pushOverlayRing(cid, ov) {
  if (!ov || ov.clip_t == null) return;
  let ring = overlayRing[cid];
  if (!ring) {
    ring = [];
    overlayRing[cid] = ring;
  }
  const ct = Number(ov.clip_t);
  latestClipT[cid] = ct;
  const n = ring.length;
  if (n > 0) {
    const lastT = Number(ring[n - 1].clip_t);
    if (ct === lastT) {
      ring[n - 1] = ov;
      return;
    }
    if (lastT - ct > 2.0) {
      ring.length = 0;
    }
  }
  ring.push(ov);
  if (ring.length > 48) ring.shift();
}

function resolveSyncedOverlay(cid, mediaTime, dur) {
  const ring = overlayRing[cid];
  const latestOv = latestOverlay && latestOverlay.cameras ? latestOverlay.cameras[cid] : null;
  if (!ring || ring.length === 0) return { ov: latestOv, alpha: 0, ovNext: null, extrapDt: 0 };
  const n = ring.length;
  if (n === 1) {
    let dt = mediaTime - Number(ring[0].clip_t);
    if (dur > 1.0 && dt < -dur * 0.5) dt += dur;
    return { ov: ring[0], alpha: 0, ovNext: null, extrapDt: Math.max(0, Math.min(0.033, dt)) };
  }
  for (let i = n - 2; i >= 0; i--) {
    const a = ring[i];
    const b = ring[i + 1];
    const t0 = Number(a.clip_t);
    const t1 = Number(b.clip_t);
    const span = t1 - t0;
    if (span > 0.0005 && span <= 0.60 && mediaTime >= t0 && mediaTime <= t1) {
      const alpha = Math.max(0, Math.min(1, (mediaTime - t0) / span));
      return { ov: a, alpha, ovNext: b, extrapDt: 0 };
    }
  }
  const last = ring[n - 1];
  const tLast = Number(last.clip_t);
  let dt = mediaTime - tLast;
  if (dur > 1.0 && dt < -dur * 0.5) dt += dur;
  if (dt >= 0) {
    return { ov: last, alpha: 0, ovNext: null, extrapDt: Math.min(0.033, dt) };
  }
  // If mediaTime is slightly older than ring[0], pick nearest oldest snapshot
  return { ov: ring[0], alpha: 0, ovNext: null, extrapDt: 0 };
}

function drawTileAtTime(cid, node, mediaTime, nowMs) {
  if (renderMode !== 'canvas' || !node.active) return;
  const { video, canvas, ctx } = node;
  if (!node.ro) {
    const cw0 = canvas.clientWidth | 0;
    const ch0 = canvas.clientHeight | 0;
    if (cw0 > 0 && ch0 > 0 && (canvas.width !== cw0 || canvas.height !== ch0)) {
      canvas.width = cw0;
      canvas.height = ch0;
    }
  }
  const cw = canvas.width;
  const ch = canvas.height;
  if (cw <= 0 || ch <= 0) return;

  // Smooth deadbanded PLL keeping video ~120ms behind latest backend clip_t
  const dur = Number.isFinite(video.duration) && video.duration > 1.0 ? video.duration : 0;
  const latestT = latestClipT[cid];
  if (latestT != null && dur > 1.0 && video.readyState >= 2 && !video.seeking) {
    const targetPlayT = (Number(latestT) - 0.120 + dur) % dur;
    let err = targetPlayT - mediaTime;
    if (err > dur * 0.5) err -= dur;
    else if (err < -dur * 0.5) err += dur;
    const lastSync = lastSyncByCam[cid] || 0;
    if (Math.abs(err) > 0.60) {
      if ((nowMs - lastSync) > 600) {
        try {
          video.currentTime = targetPlayT;
          video.playbackRate = 1.0;
        } catch (e) {}
        lastSyncByCam[cid] = nowMs;
      }
    } else if (Math.abs(err) < 0.05) {
      if (Math.abs(video.playbackRate - 1.0) > 0.005) video.playbackRate = 1.0;
    } else {
      const rate = Math.max(0.90, Math.min(1.10, 1.0 + err * 0.45));
      if (Math.abs(video.playbackRate - rate) > 0.008) video.playbackRate = rate;
    }
  }

  const synced = resolveSyncedOverlay(cid, mediaTime, dur);
  const ov = synced.ov;
  if (!ov) return;

  ctx.clearRect(0, 0, cw, ch);
  const srcW = Number(ov.w || video.videoWidth || 832);
  const srcH = Number(ov.h || video.videoHeight || 480);
  const scale = Math.min(cw / srcW, ch / srcH);
  const drawW = srcW * scale;
  const drawH = srcH * scale;
  const offX = (cw - drawW) * 0.5;
  const offY = (ch - drawH) * 0.5;

  // Draw counting lines in one batched path
  const lines = ov.lines || cameraLines[cid] || [];
  if (lines.length > 0) {
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      ctx.moveTo(offX + ln[0] * scale, offY + ln[1] * scale);
      ctx.lineTo(offX + ln[2] * scale, offY + ln[3] * scale);
    }
    ctx.stroke();
  }

  // Build interpolated / rendered track boxes
  const tracks0 = ov.tracks || [];
  let nextByTid = null;
  if (synced.ovNext && synced.ovNext.tracks) {
    nextByTid = new Map();
    const nt = synced.ovNext.tracks;
    for (let i = 0; i < nt.length; i++) nextByTid.set(nt[i][0], nt[i]);
  }
  const alpha = synced.alpha;
  const extrapDt = synced.extrapDt;
  const rectsByCls = [[], [], [], [], [], []];
  const labels = [];

  for (let i = 0; i < tracks0.length; i++) {
    const tr = tracks0[i];
    const tid = tr[0];
    const cls = tr[1];
    let bx1 = tr[2], by1 = tr[3], bx2 = tr[4], by2 = tr[5];
    let gid = tr[6], spd = tr[7];
    if (nextByTid !== null) {
      const tr1 = nextByTid.get(tid);
      if (tr1) {
        bx1 = bx1 + (tr1[2] - bx1) * alpha;
        by1 = by1 + (tr1[3] - by1) * alpha;
        bx2 = bx2 + (tr1[4] - bx2) * alpha;
        by2 = by2 + (tr1[5] - by2) * alpha;
        if (tr1[6]) gid = tr1[6];
        if (tr1[7] != null) spd = tr1[7];
      }
    } else if (extrapDt > 0) {
      const dx = Number(tr[8] || 0) * extrapDt;
      const dy = Number(tr[9] || 0) * extrapDt;
      bx1 += dx; by1 += dy; bx2 += dx; by2 += dy;
    }
    const x1 = offX + bx1 * scale;
    const y1 = offY + by1 * scale;
    const w = Math.max(2, (bx2 - bx1) * scale);
    const h = Math.max(2, (by2 - by1) * scale);
    const bucket = rectsByCls[cls >= 0 && cls <= 5 ? cls : 0];
    bucket.push(x1, y1, w, h);

    let label = '#' + tid;
    if (gid) label += ' ' + String(gid).replace('G-', 'G');
    if (spd != null) label += ' ' + Math.round(spd) + 'k';
    labels.push(x1, y1, cls, label);
  }

  ctx.lineWidth = 1.8;
  for (let c = 0; c < 6; c++) {
    const b = rectsByCls[c];
    if (b.length === 0) continue;
    ctx.strokeStyle = CLASS_COLORS[c] || '#22c55e';
    ctx.beginPath();
    for (let j = 0; j < b.length; j += 4) {
      ctx.rect(b[j], b[j + 1], b[j + 2], b[j + 3]);
    }
    ctx.stroke();
  }

  ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  if (labels.length > 0) {
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    for (let j = 0; j < labels.length; j += 4) {
      const ly = Math.max(14, labels[j + 1]);
      const tw = labels[j + 3].length * 6.6 + 6;
      ctx.fillRect(labels[j], ly - 13, tw, 13);
    }
    for (let j = 0; j < labels.length; j += 4) {
      const ly = Math.max(14, labels[j + 1]);
      ctx.fillStyle = CLASS_COLORS[labels[j + 2]] || '#22c55e';
      ctx.fillText(labels[j + 3], labels[j] + 3, ly - 3);
    }
  }

  const shownCount = tracks0.length;
  const badge = `${cid} | ${shownCount} trk | ${Number(ov.fps || 0).toFixed(1)} fps`;
  const bw = badge.length * 6.6 + 10;
  ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
  ctx.fillRect(offX + 6, offY + 6, bw, 18);
  ctx.fillStyle = '#38bdf8';
  ctx.fillText(badge, offX + 11, offY + 18);
}

function attachTileVideoCallback(cid, node) {
  const video = node.video;
  if (typeof video.requestVideoFrameCallback === 'function') {
    node.usesRvfc = true;
    const onFrame = (nowMs, metadata) => {
      if (!node.active) return;
      const mt =
        metadata && metadata.mediaTime != null
          ? Number(metadata.mediaTime)
          : video.currentTime;
      drawTileAtTime(cid, node, mt, nowMs);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  }
}

function applyRenderView() {
  const sel = document.getElementById('cam-select');
  const val = (sel && sel.value) || 'grid';
  const img = document.getElementById('hud');
  const grid = document.getElementById('video-grid');
  const pageCtrl = document.getElementById('page-controls');
  const pageInfo = document.getElementById('page-info');
  const hasVideos = Object.keys(videoUrls || {}).length > 0;
  if (renderMode === 'canvas' && hasVideos) {
    img.style.display = 'none';
    img.removeAttribute('src');
    grid.style.display = 'grid';
    const allVideoCids = camList.filter(c => Boolean(videoUrls[c]));
    let visibleCids = [];
    if (val === 'grid') {
      const totalPages = Math.max(1, Math.ceil(allVideoCids.length / Math.max(1, pageSize)));
      if (pageIdx >= totalPages) pageIdx = totalPages - 1;
      if (pageIdx < 0) pageIdx = 0;
      const start = pageIdx * pageSize;
      visibleCids = allVideoCids.slice(start, start + pageSize);
      if (pageCtrl) {
        pageCtrl.style.display = allVideoCids.length > 4 ? 'inline-flex' : 'none';
      }
      if (pageInfo) pageInfo.textContent = (pageIdx + 1) + '/' + totalPages;
    } else {
      visibleCids = videoUrls[val] ? [val] : [];
      if (pageCtrl) pageCtrl.style.display = 'none';
    }
    grid.classList.toggle('single', visibleCids.length <= 1);
    grid.classList.toggle(
      'cols-3',
      val === 'grid' &&
        (pageSize === 9 || (pageSize === 16 && visibleCids.length <= 9)) &&
        visibleCids.length > 4
    );
    grid.classList.toggle('cols-4', val === 'grid' && pageSize === 16 && visibleCids.length > 9);
    const isGridVal = val === 'grid';
    const sameSet =
      tileIsGrid === isGridVal &&
      visibleCids.length === Object.keys(tileNodes).length &&
      visibleCids.every(c => Boolean(tileNodes[c]));
    if (!sameSet) {
      tileIsGrid = isGridVal;
      clearVideoGrid();
      for (const cid of visibleCids) {
        const tile = document.createElement('div');
        tile.className = 'cam-tile';
        const video = document.createElement('video');
        video.muted = true;
        video.autoplay = true;
        video.loop = true;
        video.playsInline = true;
        video.preload = 'auto';
        const baseVidUrl = videoUrls[cid] + (val === 'grid' ? '?quality=grid' : '');
        video.src = withApiKeyQuery(baseVidUrl);
        const canvas = document.createElement('canvas');
        tile.appendChild(video);
        tile.appendChild(canvas);
        grid.appendChild(tile);
        const node = {
          video,
          canvas,
          ctx: canvas.getContext('2d'),
          active: true,
          usesRvfc: false,
          ro: null,
        };
        attachTileObserver(node);
        attachTileVideoCallback(cid, node);
        tileNodes[cid] = node;
        video.play().catch(() => {});
      }
    }
  } else {
    renderMode = 'mjpeg';
    clearVideoGrid();
    grid.style.display = 'none';
    if (pageCtrl) pageCtrl.style.display = 'none';
    img.style.display = 'block';
    if (val === 'grid') img.src = withApiKeyQuery('/api/v1/grid.mjpeg');
    else if (val === 'single') img.src = withApiKeyQuery('/api/v1/stream.mjpeg');
    else img.src = withApiKeyQuery('/api/v1/cameras/' + encodeURIComponent(val) + '/stream.mjpeg');
  }
  updateModeBtn();
}

function drawOverlaysLoop(nowMs) {
  if (renderMode === 'canvas') {
    for (const [cid, node] of Object.entries(tileNodes)) {
      if (!node.usesRvfc && node.active) {
        drawTileAtTime(cid, node, node.video.currentTime, nowMs || performance.now());
      }
    }
  }
  requestAnimationFrame(drawOverlaysLoop);
}

async function initCameras() {
  try {
    const data = await apiFetch('/api/v1/cameras').then(r => r.json());
    const sel = document.getElementById('cam-select');
    sel.innerHTML = '';
    camMode = data.mode || 'single';
    camList = data.cameras || [];
    videoUrls = data.video_urls || {};
    cameraLines = data.camera_lines || {};
    if (camMode === 'multi' && camList.length > 0) {
      const optG = document.createElement('option');
      optG.value = 'grid';
      optG.textContent = 'Grid (' + camList.length + ' cams)';
      sel.appendChild(optG);
      for (const cid of camList) {
        const opt = document.createElement('option');
        opt.value = cid;
        opt.textContent = cid;
        sel.appendChild(opt);
      }
      renderMode = Object.keys(videoUrls).length > 0 ? 'canvas' : 'mjpeg';
      if (camList.length >= 9) {
        pageSize = 9;
        const ps = document.getElementById('page-size');
        if (ps) ps.value = '9';
      }
    } else {
      const opt = document.createElement('option');
      opt.value = 'single';
      opt.textContent = camList[0] || 'cam0';
      sel.appendChild(opt);
      renderMode = 'mjpeg';
    }
    applyRenderView();
    connectLiveWs();
  } catch (e) {}
}

document.getElementById('cam-select').addEventListener('change', () => {
  pageIdx = 0;
  applyRenderView();
  if (renderMode === 'canvas') connectLiveWs();
});

document.getElementById('page-size').addEventListener('change', (ev) => {
  pageSize = Math.max(1, Number(ev.target.value || 4));
  pageIdx = 0;
  applyRenderView();
  if (renderMode === 'canvas') connectLiveWs();
});

document.getElementById('btn-prev').addEventListener('click', () => {
  pageIdx = Math.max(0, pageIdx - 1);
  applyRenderView();
  if (renderMode === 'canvas') connectLiveWs();
});

document.getElementById('btn-next').addEventListener('click', () => {
  pageIdx += 1;
  applyRenderView();
  if (renderMode === 'canvas') connectLiveWs();
});

document.getElementById('btn-mode').addEventListener('click', () => {
  if (Object.keys(videoUrls || {}).length === 0) return;
  renderMode = renderMode === 'canvas' ? 'mjpeg' : 'canvas';
  applyRenderView();
  connectLiveWs();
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

function renderDrawer(globals, violations) {
  const box = document.getElementById('drawer-content');
  if (activeTab === 'global') {
    const rows = (globals.items || []).map(g => {
      const cams = (g.tracklets || [])
        .map(t => `${esc(t.camera_id)}#${esc(t.track_id)}`)
        .join(', ');
      return `<tr><td><span class="badge">${esc(g.global_id)}</span></td>` +
        `<td>${esc(g.class_name)}</td><td>${cams}</td></tr>`;
    }).join('');
    box.innerHTML =
      '<table><thead><tr><th>G-ID</th><th>Cls</th><th>Tracklets</th></tr></thead>' +
      `<tbody>${rows || '<tr><td colspan="3">No global tracks yet</td></tr>'}</tbody></table>`;
  } else {
    const rows = (violations.items || []).map(v =>
      `<tr><td>${esc(v.camera_id)}</td><td>#${esc(v.track_id)}</td>` +
      `<td><span class="badge badge-danger">${esc(v.violation_type)}</span></td></tr>`
    ).join('');
    box.innerHTML =
      '<table><thead><tr><th>Cam</th><th>Trk</th><th>Type</th></tr></thead>' +
      `<tbody>${rows || '<tr><td colspan="3">No violations</td></tr>'}</tbody></table>`;
  }
}

async function refreshTables() {
  try {
    const [tel, fl, glb, vio] = await Promise.all([
      apiFetch('/api/v1/telemetry?limit=1').then(r => r.json()),
      apiFetch('/api/v1/flow?limit=20').then(r => r.json()),
      apiFetch('/api/v1/global-tracks?limit=50').then(r => r.json()),
      apiFetch('/api/v1/violations?limit=50').then(r => r.json()),
    ]);
    if (tel.items && tel.items.length > 0) applyTelemetry(tel.items[0]);
    document.getElementById('k-flw').textContent = sumFlowTotals(fl.totals);
    document.getElementById('k-gid').textContent = Number(glb.total || 0);
    if (drawerOpen) renderDrawer(glb, vio);
  } catch (e) {}
}

let activeWs = null;
function connectLiveWs() {
  try {
    if (activeWs) activeWs.close();
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wantOv = renderMode === 'canvas' ? '1' : '0';
    let camsParam = '';
    if (wantOv === '1') {
      const visible = Object.keys(tileNodes);
      if (visible.length > 0) {
        camsParam = '&cams=' + encodeURIComponent(visible.join(','));
      }
    }
    const qs = `include_frame=0&include_overlay=${wantOv}${camsParam}`;
    const wsPath = `${proto}//${location.host}/ws/live?${qs}`;
    const wsUrl = withApiKeyQuery(wsPath);
    const ws = new WebSocket(wsUrl);
    activeWs = ws;
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      const nowMs = performance.now();
      if (msg.telemetry && (nowMs - lastTelDomMs) >= 250) {
        lastTelDomMs = nowMs;
        applyTelemetry(msg.telemetry);
      }
      if (msg.flow_totals && (nowMs - lastFlowDomMs) >= 250) {
        lastFlowDomMs = nowMs;
        document.getElementById('k-flw').textContent = sumFlowTotals(msg.flow_totals);
      }
      if (msg.overlay && msg.overlay.cameras) {
        latestOverlay = msg.overlay;
        for (const [cid, ov] of Object.entries(msg.overlay.cameras)) {
          pushOverlayRing(cid, ov);
        }
      }
    };
  } catch (e) {}
}

updateApiKeyBtn();
initCameras();
requestAnimationFrame(drawOverlaysLoop);
setInterval(refreshTables, 1500);
refreshTables();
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
                query_key_list[0]
                if (query_key_list and (path.endswith(".mjpeg") or path.endswith(".mp4")))
                else None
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
    poll_interval_sec: float = 0.005,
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
    video_sources: Mapping[str, str | FsPath] | None = None,
    grid_video_sources: Mapping[str, str | FsPath] | None = None,
    camera_lines: Mapping[str, list[list[Any]]] | None = None,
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
    resolved_videos: dict[str, FsPath] = {
        str(k): FsPath(v) for k, v in (video_sources or {}).items()
    }
    resolved_grid_videos: dict[str, FsPath] = {
        str(k): FsPath(v) for k, v in (grid_video_sources or {}).items()
    }
    resolved_camera_lines: dict[str, list[list[Any]]] = {
        str(k): list(v) for k, v in (camera_lines or {}).items()
    }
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

        prom = (
            PrometheusMetricsBuilder()
            .add_gauge("traffic_vn_up", up_val)
            .add_gauge("traffic_vn_active_mjpeg_streams", cur_mjpeg)
            .add_gauge("traffic_vn_active_ws_connections", cur_ws)
            .add_gauge("traffic_vn_latest_fps", latest_fps)
            .add_gauge("traffic_vn_vram_mb", vram_mb)
            .add_gauge("traffic_vn_rss_mb", rss_mb)
            .add_gauge("traffic_vn_flow_total", flow_total)
            .add_gauge("traffic_vn_plates_total", plates_total)
            .add_gauge("traffic_vn_violations_total", violations_total)
            .add_gauge("traffic_vn_global_tracks_total", global_tracks_total)
        )
        return Response(
            content=prom.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/v1/cameras")
    def get_cameras() -> dict[str, Any]:
        if multi_hub is not None:
            cams = multi_hub.camera_ids()
            v_urls = {
                cid: f"/api/v1/cameras/{cid}/video.mp4"
                for cid in cams
                if cid in resolved_videos and resolved_videos[cid].is_file()
            }
            return {
                "mode": "multi",
                "cameras": cams,
                "grid_url": "/api/v1/grid.mjpeg",
                "video_urls": v_urls,
                "camera_lines": resolved_camera_lines,
            }
        v_urls = (
            {camera_id: f"/api/v1/cameras/{camera_id}/video.mp4"}
            if (camera_id in resolved_videos and resolved_videos[camera_id].is_file())
            else {}
        )
        return {
            "mode": "single",
            "cameras": [camera_id],
            "grid_url": "/api/v1/stream.mjpeg",
            "video_urls": v_urls,
            "camera_lines": resolved_camera_lines,
        }

    @app.get("/api/v1/cameras/{cam_id}/video.mp4", response_model=None)
    def stream_cam_video(
        cam_id: str = Path(..., pattern=_CAM_ID_PATTERN),
        quality: str | None = Query(default=None),
    ) -> Response:
        path = (
            resolved_grid_videos.get(cam_id)
            if (quality == "grid" and cam_id in resolved_grid_videos)
            else resolved_videos.get(cam_id)
        )
        if path is None or not path.is_file():
            path = resolved_videos.get(cam_id)
        if path is None or not path.is_file():
            return JSONResponse(status_code=404, content={"detail": "Video source not found"})
        return FileResponse(path, media_type="video/mp4")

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
        include_overlay: bool = Query(default=False),
        cams: str | None = Query(default=None),
    ) -> None:
        nonlocal active_ws_clients
        cam_filter: set[str] | None = (
            {c.strip() for c in cams.split(",") if c.strip()} if cams else None
        )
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
        effective_poll = (
            min(ws_poll_interval_sec, 0.030) if include_overlay else ws_poll_interval_sec
        )
        try:
            await websocket.accept()
            if (include_frame or not include_overlay) and hasattr(target_hub, "add_viewer"):
                target_hub.add_viewer()
                viewer_added = True
            last_seq = -1
            last_overlay_seq = -1
            last_cam_seqs: dict[str, int] = {}
            last_tel_ws_t = 0.0
            snap_cams_fn = (
                getattr(multi_hub, "snapshot_overlay_for_cams", None)
                if multi_hub is not None
                else None
            )

            async def _send_ws(payload_dict: dict[str, Any]) -> None:
                if _ORJSON is not None:
                    text_data = _ORJSON.dumps(payload_dict).decode("utf-8")
                    await asyncio.wait_for(
                        websocket.send_text(text_data),
                        timeout=ws_send_timeout_sec,
                    )
                else:
                    await asyncio.wait_for(
                        websocket.send_json(payload_dict),
                        timeout=ws_send_timeout_sec,
                    )

            try:
                while not shutdown_event.is_set():
                    seq, payload = target_hub.snapshot(include_frame=include_frame)
                    ov_seq = -1
                    cam_seqs: dict[str, int] = {}
                    ov_data: dict[str, Any] = {}
                    if include_overlay and multi_hub is not None:
                        if callable(snap_cams_fn):
                            ov_seq, cam_seqs, ov_data = snap_cams_fn(cam_filter)
                        else:
                            ov_seq, ov_data = multi_hub.snapshot_overlay()
                    has_new_hub = seq > last_seq and bool(payload)
                    any_cam_dirty = bool(cam_seqs) and any(
                        cam_seqs.get(k, 0) > last_cam_seqs.get(k, -1) for k in cam_seqs
                    )
                    has_new_ov = (
                        include_overlay
                        and bool(ov_data)
                        and (any_cam_dirty or (not cam_seqs and ov_seq > last_overlay_seq))
                    )
                    if has_new_hub or has_new_ov:
                        if seq > last_seq:
                            last_seq = seq
                        if ov_seq > last_overlay_seq:
                            last_overlay_seq = ov_seq
                        for ck, cv in cam_seqs.items():
                            if cv > last_cam_seqs.get(ck, -1):
                                last_cam_seqs[ck] = cv
                        out_msg: dict[str, Any] = dict(payload) if payload else {"seq": last_seq}
                        if has_new_ov or (include_overlay and ov_data):
                            now_ws = time.monotonic()
                            emit_tel = (now_ws - last_tel_ws_t) >= 0.25 or last_tel_ws_t <= 0.0
                            if emit_tel:
                                last_tel_ws_t = now_ws
                                if "telemetry" not in out_msg and ov_data.get("telemetry"):
                                    out_msg["telemetry"] = ov_data["telemetry"]
                                if "flow_totals" not in out_msg and "flow_totals" in ov_data:
                                    out_msg["flow_totals"] = ov_data["flow_totals"]
                            ov_clean = {
                                k: v
                                for k, v in ov_data.items()
                                if k not in {"telemetry", "flow_totals"}
                            }
                            raw_cams = ov_data.get("cameras")
                            if isinstance(raw_cams, dict):
                                cams_out: dict[str, Any] = {}
                                for cid_k, cam_v in raw_cams.items():
                                    if cam_filter is not None and cid_k not in cam_filter:
                                        continue
                                    if (
                                        isinstance(cam_v, dict)
                                        and cid_k in resolved_camera_lines
                                        and "lines" in cam_v
                                    ):
                                        cam_slim = dict(cam_v)
                                        cam_slim.pop("lines", None)
                                        cams_out[cid_k] = cam_slim
                                    else:
                                        cams_out[cid_k] = cam_v
                                ov_clean["cameras"] = cams_out
                            out_msg["overlay"] = ov_clean
                        await _send_ws(out_msg)
                    else:
                        if last_seq < 0:
                            last_seq = 0
                            try:
                                tel_items = await asyncio.to_thread(store.query_telemetry, limit=1)
                                flow_data = await asyncio.to_thread(store.query_flow, limit=10)
                                init_msg: dict[str, Any] = {
                                    "seq": 0,
                                    "telemetry": tel_items[0] if tel_items else None,
                                    "flow_totals": flow_data.get("totals", {}),
                                    "frame_jpeg_b64": None,
                                }
                            except (sqlite3.Error, AppError):
                                init_msg = {"seq": 0, "telemetry": None, "flow_totals": {}}
                            if include_overlay and ov_data:
                                ov_init = {
                                    k: v
                                    for k, v in ov_data.items()
                                    if k not in {"telemetry", "flow_totals"}
                                }
                                raw_init_cams = ov_data.get("cameras")
                                if cam_filter is not None and isinstance(raw_init_cams, dict):
                                    ov_init["cameras"] = {
                                        k: v for k, v in raw_init_cams.items() if k in cam_filter
                                    }
                                init_msg["overlay"] = ov_init
                            await _send_ws(init_msg)
                    await asyncio.sleep(effective_poll)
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
