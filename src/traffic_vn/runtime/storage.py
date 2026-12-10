"""Thread-safe SQLite WAL event store for flow counts, violations, plates, and telemetry."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from traffic_vn.schemas import (
    FlowCountEvent,
    TelemetrySnapshot,
    TrackPlateState,
    ViolationEvent,
    ViolationPlateUpdate,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS flow_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    line_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    footpoint_x REAL NOT NULL,
    footpoint_y REAL NOT NULL,
    UNIQUE(camera_id, line_id, track_id, frame_idx, direction)
);

CREATE TABLE IF NOT EXISTS violations (
    event_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    violation_type TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    plate_text TEXT,
    speed_kmh REAL,
    world_x_m REAL,
    world_y_m REAL,
    bbox_json TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    evidence_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS confirmed_plates (
    camera_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    plate_text TEXT NOT NULL,
    conf REAL NOT NULL,
    consensus_ratio REAL NOT NULL,
    valid_votes INTEGER NOT NULL,
    updated_frame_idx INTEGER NOT NULL,
    PRIMARY KEY(camera_id, track_id)
);

CREATE TABLE IF NOT EXISTS telemetry_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_iso TEXT NOT NULL,
    profile_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    detector_runs INTEGER NOT NULL,
    motion_skipped_frames INTEGER NOT NULL,
    effective_fps REAL NOT NULL,
    latency_p95_ms REAL NOT NULL,
    active_tracks INTEGER NOT NULL,
    confirmed_plates INTEGER NOT NULL,
    total_violations INTEGER NOT NULL,
    peak_vram_mb REAL NOT NULL,
    peak_rss_mb REAL NOT NULL
);
"""


class SQLiteEventStore:
    """Persistent WAL SQLite store safe for concurrent AI writer and FastAPI readers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._persisted_plates: dict[tuple[str, int], tuple[str, int, float]] = {}
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def __enter__(self) -> SQLiteEventStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def query_journal_mode(self) -> str:
        """Query live SQLite journal_mode pragma (expected 'wal')."""
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    def record_flow_events(self, events: Sequence[FlowCountEvent]) -> None:
        """Persist new directional line-crossing events idempotently."""
        if not events:
            return
        rows = [
            (
                ev.camera_id,
                ev.line_id,
                ev.direction,
                ev.track_id,
                int(ev.class_id),
                ev.class_name,
                ev.frame_idx,
                ev.ts_ms,
                ev.footpoint_px[0],
                ev.footpoint_px[1],
            )
            for ev in events
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO flow_events (
                    camera_id, line_id, direction, track_id, class_id,
                    class_name, frame_idx, ts_ms, footpoint_x, footpoint_y
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def record_violations(self, events: Sequence[ViolationEvent]) -> None:
        """Persist confirmed ViolationEvents, preserving non-null plate_text on replay."""
        if not events:
            return
        rows = [
            (
                ev.event_id,
                ev.camera_id,
                ev.track_id,
                ev.violation_type,
                ev.rule_id,
                int(ev.class_id),
                ev.class_name,
                ev.plate_text,
                ev.speed_kmh,
                ev.world_xy_m[0] if ev.world_xy_m is not None else None,
                ev.world_xy_m[1] if ev.world_xy_m is not None else None,
                json.dumps(list(ev.bbox_xyxy)),
                ev.frame_idx,
                ev.ts_ms,
                json.dumps(ev.evidence),
            )
            for ev in events
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO violations (
                    event_id, camera_id, track_id, violation_type, rule_id,
                    class_id, class_name, plate_text, speed_kmh, world_x_m,
                    world_y_m, bbox_json, frame_idx, ts_ms, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    plate_text = COALESCE(violations.plate_text, excluded.plate_text)
                """,
                rows,
            )
            self._conn.commit()

    def apply_plate_updates(self, updates: Sequence[ViolationPlateUpdate]) -> None:
        """Attach late-confirmed license plates to previously persisted violation rows."""
        if not updates:
            return
        rows = [(u.plate_text, u.event_id) for u in updates]
        with self._lock:
            self._conn.executemany(
                "UPDATE violations SET plate_text = ? WHERE event_id = ?",
                rows,
            )
            self._conn.commit()

    def upsert_confirmed_plates(
        self,
        camera_id: str,
        plate_states: dict[int, TrackPlateState],
        *,
        frame_idx: int,
    ) -> None:
        """Upsert confirmed track license plates into confirmed_plates table when dirty."""
        with self._lock:
            dirty_rows: list[tuple[str, int, str, float, float, int, int]] = []
            updates: list[tuple[tuple[str, int], tuple[str, int, float]]] = []
            for st in plate_states.values():
                if st.status != "CONFIRMED" or not st.plate_text:
                    continue
                tid = int(st.track_id)
                key = (camera_id, tid)
                sig = (st.plate_text, int(st.valid_votes), round(float(st.conf), 4))
                if self._persisted_plates.get(key) == sig:
                    continue
                dirty_rows.append(
                    (
                        camera_id,
                        tid,
                        st.plate_text,
                        float(st.conf),
                        float(st.consensus_ratio),
                        int(st.valid_votes),
                        int(frame_idx),
                    )
                )
                updates.append((key, sig))

            if not dirty_rows:
                return
            self._conn.executemany(
                """
                INSERT INTO confirmed_plates (
                    camera_id, track_id, plate_text, conf,
                    consensus_ratio, valid_votes, updated_frame_idx
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id, track_id) DO UPDATE SET
                    plate_text = excluded.plate_text,
                    conf = excluded.conf,
                    consensus_ratio = excluded.consensus_ratio,
                    valid_votes = excluded.valid_votes,
                    updated_frame_idx = excluded.updated_frame_idx
                """,
                dirty_rows,
            )
            self._conn.commit()
            for key, sig in updates:
                self._persisted_plates[key] = sig

    def record_telemetry(self, snap: TelemetrySnapshot) -> None:
        """Insert a single telemetry snapshot row."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry_snapshots (
                    ts_iso, profile_name, backend, camera_id, frame_idx,
                    detector_runs, motion_skipped_frames, effective_fps,
                    latency_p95_ms, active_tracks, confirmed_plates,
                    total_violations, peak_vram_mb, peak_rss_mb
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.ts_iso,
                    snap.profile_name,
                    snap.backend,
                    snap.camera_id,
                    snap.frame_idx,
                    snap.detector_runs,
                    snap.motion_skipped_frames,
                    snap.effective_fps,
                    snap.latency_p95_ms,
                    snap.active_tracks,
                    snap.confirmed_plates,
                    snap.total_violations,
                    snap.peak_vram_mb,
                    snap.peak_rss_mb,
                ),
            )
            self._conn.commit()

    def query_telemetry(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch latest telemetry snapshots ordered descending by id."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM telemetry_snapshots ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def query_flow(self, *, limit: int = 100) -> dict[str, Any]:
        """Return aggregated directional class totals and recent line-crossing events."""
        with self._lock:
            agg_rows = self._conn.execute(
                """
                SELECT line_id, direction, class_name, COUNT(*) AS cnt
                FROM flow_events
                GROUP BY line_id, direction, class_name
                """
            ).fetchall()
            totals: dict[str, dict[str, dict[str, int]]] = {}
            for r in agg_rows:
                line_map = totals.setdefault(str(r["line_id"]), {})
                dir_map = line_map.setdefault(str(r["direction"]), {})
                dir_map[str(r["class_name"])] = int(r["cnt"])

            recent_rows = self._conn.execute(
                "SELECT * FROM flow_events ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return {"totals": totals, "recent": [dict(r) for r in recent_rows]}

    def query_plates(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch confirmed license plates ordered by latest updated_frame_idx."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM confirmed_plates ORDER BY updated_frame_idx DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def query_violations(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch violation events ordered by most recent ts_ms."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM violations ORDER BY ts_ms DESC, frame_idx DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def row_counts(self) -> dict[str, int]:
        """Return exact row counts across all 4 tables (useful for soak test checks)."""
        with self._lock:
            out: dict[str, int] = {}
            for table in ("flow_events", "violations", "confirmed_plates", "telemetry_snapshots"):
                row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                out[table] = int(row[0]) if row else 0
            return out

    def close(self) -> None:
        """Checkpoint WAL cleanly and close SQLite connection."""
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    self._conn.commit()
                except sqlite3.Error:
                    pass
                self._conn.close()
