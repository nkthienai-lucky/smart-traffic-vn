"""Thread-safe SQLite WAL event store for flow counts, violations, plates, and telemetry."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from cv_edge_sdk.observability.errors import AppError as SdkAppError
from cv_edge_sdk.runtime import SQLiteWalConnection

from traffic_vn.errors import AppError, ErrorCode, wrap_sdk_error
from traffic_vn.schemas import (
    FlowCountEvent,
    GlobalTrackLink,
    PlateAnomalyEvent,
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

CREATE TABLE IF NOT EXISTS global_tracks (
    global_id TEXT PRIMARY KEY,
    class_name TEXT NOT NULL,
    plate_text TEXT,
    first_seen_ms INTEGER NOT NULL,
    last_seen_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tracklet_links (
    camera_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    global_id TEXT NOT NULL,
    class_name TEXT NOT NULL,
    plate_text TEXT,
    match_tier TEXT NOT NULL,
    match_cost REAL NOT NULL,
    visual_sim REAL NOT NULL,
    st_penalty REAL NOT NULL,
    first_seen_ms INTEGER NOT NULL,
    last_seen_ms INTEGER NOT NULL,
    PRIMARY KEY(camera_id, track_id)
);

CREATE TABLE IF NOT EXISTS plate_anomalies (
    anomaly_id TEXT PRIMARY KEY,
    plate_text TEXT NOT NULL,
    cam_a TEXT NOT NULL,
    track_a INTEGER NOT NULL,
    cam_b TEXT NOT NULL,
    track_b INTEGER NOT NULL,
    ts_a_ms INTEGER NOT NULL,
    ts_b_ms INTEGER NOT NULL,
    reason TEXT NOT NULL,
    visual_sim REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracklet_links_gid_seen
    ON tracklet_links(global_id, first_seen_ms);
CREATE INDEX IF NOT EXISTS idx_global_tracks_last_seen
    ON global_tracks(last_seen_ms DESC);
CREATE INDEX IF NOT EXISTS idx_violations_ts_frame
    ON violations(ts_ms DESC, frame_idx DESC);
CREATE INDEX IF NOT EXISTS idx_confirmed_plates_frame
    ON confirmed_plates(updated_frame_idx DESC);
CREATE INDEX IF NOT EXISTS idx_flow_events_line_dir_cls
    ON flow_events(line_id, direction, class_name);
"""

_COUNT_TABLE_QUERIES: dict[str, str] = {
    "telemetry": "SELECT COUNT(*) FROM telemetry_snapshots",
    "flow_events": "SELECT COUNT(*) FROM flow_events",
    "violations": "SELECT COUNT(*) FROM violations",
    "confirmed_plates": "SELECT COUNT(*) FROM confirmed_plates",
    "global_tracks": "SELECT COUNT(*) FROM global_tracks",
    "tracklet_links": "SELECT COUNT(*) FROM tracklet_links",
    "plate_anomalies": "SELECT COUNT(*) FROM plate_anomalies",
}


class _ConnProxy:
    """Delegate sqlite3.Connection access while mirroring trace callbacks to _read_conn."""

    def __init__(self, write_conn: sqlite3.Connection, read_conn: sqlite3.Connection) -> None:
        self._write_conn = write_conn
        self._read_conn = read_conn

    def set_trace_callback(self, trace_callback: Callable[[str], object] | None) -> None:
        self._write_conn.set_trace_callback(trace_callback)
        if self._read_conn is not self._write_conn:
            self._read_conn.set_trace_callback(trace_callback)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._write_conn, name)


class SQLiteEventStore:
    """Persistent WAL SQLite store safe for concurrent AI writer and FastAPI readers."""

    def __init__(self, db_path: str | Path) -> None:
        raw_path = str(db_path)
        self.db_path = Path(db_path)
        self._db = SQLiteWalConnection(
            self.db_path,
            busy_timeout_ms=5000,
            synchronous="NORMAL",
            foreign_keys=False,
            temp_store="MEMORY",
            mmap_size_bytes=67_108_864,
            cache_size_kib=16_384,
            wal_autocheckpoint=1000,
            row_factory=sqlite3.Row,
        )
        self._lock = self._db.lock
        self._write_conn = self._db.connection
        self._closed = False
        self._persisted_plates: dict[tuple[str, int], tuple[str, int, float]] = {}
        with self._lock:
            self._write_conn.executescript(_SCHEMA_SQL)

        if raw_path == ":memory:" or raw_path.startswith("file:"):
            self._read_conn = self._write_conn
            self._read_lock: threading.RLock = self._lock
        else:
            ro_uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            try:
                self._read_conn = sqlite3.connect(
                    ro_uri,
                    uri=True,
                    isolation_level=None,
                    check_same_thread=False,
                )
                self._read_conn.row_factory = sqlite3.Row
                self._read_conn.execute("PRAGMA query_only=ON;")
                self._read_conn.execute("PRAGMA busy_timeout=5000;")
                self._read_lock = threading.RLock()
            except sqlite3.Error as exc:
                self._db.close()
                raise AppError(
                    ErrorCode.CV_API_001,
                    f"Failed to initialize read-only WAL connection ({ro_uri}): {exc}",
                ) from exc

        self._conn = _ConnProxy(self._write_conn, self._read_conn)

    def __enter__(self) -> SQLiteEventStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise AppError(ErrorCode.CV_API_001, "SQLiteEventStore is closed")

    def query_journal_mode(self) -> str:
        """Query live SQLite journal_mode pragma (expected 'wal')."""
        with self._read_lock:
            self._ensure_open()
            row = self._read_conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    def checkpoint(
        self, mode: Literal["PASSIVE", "FULL", "RESTART", "TRUNCATE"] = "PASSIVE"
    ) -> tuple[int, int, int]:
        """Trigger a SQLite WAL checkpoint returning (busy, log_frames, checkpointed)."""
        with self._lock:
            self._ensure_open()
            try:
                return self._db.checkpoint(mode)
            except SdkAppError as exc:
                raise wrap_sdk_error(exc) from exc

    def record_flow_events(self, events: Sequence[FlowCountEvent]) -> None:
        """Persist new directional line-crossing events idempotently."""
        with self._lock:
            self._ensure_open()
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
            with self._db.transaction():
                self._write_conn.executemany(
                    """
                    INSERT OR IGNORE INTO flow_events (
                        camera_id, line_id, direction, track_id, class_id,
                        class_name, frame_idx, ts_ms, footpoint_x, footpoint_y
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def record_violations(self, events: Sequence[ViolationEvent]) -> None:
        """Persist confirmed ViolationEvents, preserving non-null plate_text on replay."""
        with self._lock:
            self._ensure_open()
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
            with self._db.transaction():
                self._write_conn.executemany(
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

    def apply_plate_updates(self, updates: Sequence[ViolationPlateUpdate]) -> None:
        """Attach late-confirmed license plates to previously persisted violation rows."""
        with self._lock:
            self._ensure_open()
            if not updates:
                return
            rows = [(u.plate_text, u.event_id) for u in updates]
            with self._db.transaction():
                self._write_conn.executemany(
                    "UPDATE violations SET plate_text = ? WHERE event_id = ?",
                    rows,
                )

    def upsert_confirmed_plates(
        self,
        camera_id: str,
        plate_states: dict[int, TrackPlateState],
        *,
        frame_idx: int,
    ) -> None:
        """Upsert confirmed track license plates into confirmed_plates table when dirty."""
        with self._lock:
            self._ensure_open()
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
            with self._db.transaction():
                self._write_conn.executemany(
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
            for key, sig in updates:
                self._persisted_plates[key] = sig
            while len(self._persisted_plates) > 50_000:
                oldest_key = next(iter(self._persisted_plates))
                self._persisted_plates.pop(oldest_key, None)

    def record_telemetry(self, snap: TelemetrySnapshot) -> None:
        """Insert a single telemetry snapshot row."""
        with self._lock:
            self._ensure_open()
            with self._db.transaction():
                self._write_conn.execute(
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

    def query_telemetry(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch latest telemetry snapshots ordered descending by id."""
        with self._read_lock:
            self._ensure_open()
            cur = self._read_conn.execute(
                "SELECT * FROM telemetry_snapshots ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def query_flow(self, *, limit: int = 100) -> dict[str, Any]:
        """Return aggregated directional class totals and recent line-crossing events."""
        with self._read_lock:
            self._ensure_open()
            agg_rows = self._read_conn.execute(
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

            recent_rows = self._read_conn.execute(
                "SELECT * FROM flow_events ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return {"totals": totals, "recent": [dict(r) for r in recent_rows]}

    def query_plates(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch confirmed license plates ordered by latest updated_frame_idx."""
        with self._read_lock:
            self._ensure_open()
            cur = self._read_conn.execute(
                "SELECT * FROM confirmed_plates ORDER BY updated_frame_idx DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def query_violations(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch violation events ordered by most recent ts_ms."""
        with self._read_lock:
            self._ensure_open()
            cur = self._read_conn.execute(
                "SELECT * FROM violations ORDER BY ts_ms DESC, frame_idx DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(r) for r in cur.fetchall()]

    def upsert_global_track_links(
        self,
        links: Sequence[GlobalTrackLink],
        *,
        removed_global_ids: Sequence[str] = (),
    ) -> None:
        """Persist cross-camera MTMC global track entities and local tracklet links."""
        with self._lock:
            self._ensure_open()
            if not links and not removed_global_ids:
                return
            with self._db.transaction():
                candidate_gids: set[str] = {str(g) for g in removed_global_ids}
                if links:
                    for lk in links:
                        row = self._write_conn.execute(
                            "SELECT global_id FROM tracklet_links "
                            "WHERE camera_id = ? AND track_id = ?",
                            (lk.camera_id, int(lk.track_id)),
                        ).fetchone()
                        if row is not None and str(row[0]) != lk.global_id:
                            candidate_gids.add(str(row[0]))
                    self._write_conn.executemany(
                        """
                        INSERT INTO global_tracks (
                            global_id, class_name, plate_text, first_seen_ms, last_seen_ms
                        ) VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(global_id) DO UPDATE SET
                            plate_text = COALESCE(excluded.plate_text, global_tracks.plate_text),
                            first_seen_ms = MIN(
                                global_tracks.first_seen_ms, excluded.first_seen_ms
                            ),
                            last_seen_ms = MAX(global_tracks.last_seen_ms, excluded.last_seen_ms)
                        """,
                        [
                            (
                                lk.global_id,
                                lk.class_name,
                                lk.plate_text,
                                lk.first_seen_ms,
                                lk.last_seen_ms,
                            )
                            for lk in links
                        ],
                    )
                    self._write_conn.executemany(
                        """
                        INSERT INTO tracklet_links (
                            camera_id, track_id, global_id, class_name, plate_text,
                            match_tier, match_cost, visual_sim, st_penalty,
                            first_seen_ms, last_seen_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(camera_id, track_id) DO UPDATE SET
                            global_id = excluded.global_id,
                            plate_text = COALESCE(excluded.plate_text, tracklet_links.plate_text),
                            match_tier = excluded.match_tier,
                            match_cost = excluded.match_cost,
                            visual_sim = excluded.visual_sim,
                            st_penalty = excluded.st_penalty,
                            first_seen_ms = MIN(
                                tracklet_links.first_seen_ms, excluded.first_seen_ms
                            ),
                            last_seen_ms = MAX(tracklet_links.last_seen_ms, excluded.last_seen_ms)
                        """,
                        [
                            (
                                lk.camera_id,
                                int(lk.track_id),
                                lk.global_id,
                                lk.class_name,
                                lk.plate_text,
                                lk.match_tier,
                                float(lk.match_cost),
                                float(lk.visual_sim),
                                float(lk.st_penalty),
                                int(lk.first_seen_ms),
                                int(lk.last_seen_ms),
                            )
                            for lk in links
                        ],
                    )
                if candidate_gids:
                    self._write_conn.executemany(
                        "DELETE FROM global_tracks WHERE global_id = ? "
                        "AND NOT EXISTS (SELECT 1 FROM tracklet_links WHERE global_id = ?)",
                        [(g, g) for g in candidate_gids],
                    )

    def record_plate_anomalies(self, anomalies: Sequence[PlateAnomalyEvent]) -> None:
        """Insert idempotent duplicate-plate clone/teleportation alerts."""
        with self._lock:
            self._ensure_open()
            if not anomalies:
                return
            with self._db.transaction():
                self._write_conn.executemany(
                    """
                    INSERT OR IGNORE INTO plate_anomalies (
                        anomaly_id, plate_text, cam_a, track_a, cam_b, track_b,
                        ts_a_ms, ts_b_ms, reason, visual_sim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            a.anomaly_id,
                            a.plate_text,
                            a.cam_a,
                            int(a.track_a),
                            a.cam_b,
                            int(a.track_b),
                            int(a.ts_a_ms),
                            int(a.ts_b_ms),
                            a.reason,
                            float(a.visual_sim),
                        )
                        for a in anomalies
                    ],
                )

    def query_global_tracks(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch global cross-camera tracks and attached per-camera tracklet links."""
        with self._read_lock:
            self._ensure_open()
            grows = self._read_conn.execute(
                "SELECT * FROM global_tracks ORDER BY last_seen_ms DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            if not grows:
                return []

            global_ids = [str(gr["global_id"]) for gr in grows]
            links_by_gid: dict[str, list[dict[str, Any]]] = {}
            chunk_size = 500
            for start in range(0, len(global_ids), chunk_size):
                chunk = global_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                link_rows = self._read_conn.execute(
                    f"SELECT * FROM tracklet_links WHERE global_id IN ({placeholders}) "
                    "ORDER BY first_seen_ms ASC",
                    chunk,
                ).fetchall()
                for lr in link_rows:
                    d_lr = dict(lr)
                    links_by_gid.setdefault(str(d_lr["global_id"]), []).append(d_lr)

            out: list[dict[str, Any]] = []
            for gr in grows:
                d = dict(gr)
                d["tracklets"] = links_by_gid.get(str(d["global_id"]), [])
                out.append(d)
            return out

    def query_plate_anomalies(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch duplicate-plate anomaly events."""
        with self._read_lock:
            self._ensure_open()
            rows = self._read_conn.execute(
                "SELECT * FROM plate_anomalies ORDER BY ts_b_ms DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_table(
        self,
        table: Literal[
            "telemetry",
            "flow_events",
            "violations",
            "confirmed_plates",
            "global_tracks",
            "tracklet_links",
            "plate_anomalies",
        ],
    ) -> int:
        """Return exact row count for an allowlisted SQLite table."""
        sql = _COUNT_TABLE_QUERIES.get(table)
        if sql is None:
            raise ValueError(f"Unsupported table name: {table!r}")
        with self._read_lock:
            self._ensure_open()
            row = self._read_conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

    def row_counts(self) -> dict[str, int]:
        """Return exact row counts across all tables (useful for soak test checks)."""
        with self._read_lock:
            self._ensure_open()
            out: dict[str, int] = {}
            for key, sql in _COUNT_TABLE_QUERIES.items():
                out_key = "telemetry_snapshots" if key == "telemetry" else key
                row = self._read_conn.execute(sql).fetchone()
                out[out_key] = int(row[0]) if row else 0
            return out

    def close(self) -> None:
        """Checkpoint WAL cleanly and close SQLite writer and reader connections."""
        with self._lock, self._read_lock:
            if not self._closed:
                self._closed = True
                if self._read_conn is not self._write_conn:
                    with contextlib.suppress(sqlite3.Error):
                        self._read_conn.close()
                with contextlib.suppress(sqlite3.Error):
                    self._write_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                self._db.close()
