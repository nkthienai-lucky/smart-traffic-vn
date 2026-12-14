"""Non-blocking background LPR worker keeping LPD+OCR live at 0ms main-loop stall."""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.schemas import TrackPlateState, TrackState


class AsyncLprWorker:
    """Latest-frame background worker executing LprCascade asynchronously."""

    def __init__(self, cascade: LprCascade) -> None:
        self._cascade = cascade
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: tuple[np.ndarray | None, list[TrackState], int] | None = None
        self._states: dict[int, TrackPlateState] = {}
        self._busy = False
        self._stopped = False
        self._last_prune_frame = -1
        self.last_error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="AsyncLprWorker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait(timeout=0.5)
                if self._stopped and self._pending is None:
                    return
                item = self._pending
                self._pending = None
                self._busy = True
            assert item is not None
            frame_bgr, tracks, frame_idx = item
            try:
                if frame_bgr is None:
                    states = self._cascade.prune_stale_tracks(
                        {int(t.track_id) for t in tracks}, frame_idx=frame_idx
                    )
                else:
                    states = self._cascade.process_frame(frame_bgr, tracks, frame_idx=frame_idx)
            except Exception as exc:
                with self._cond:
                    self.last_error = exc
                    self._busy = False
                    self._cond.notify_all()
            else:
                with self._cond:
                    self._states = dict(states)
                    self._busy = False
                    self._cond.notify_all()

    def _enqueue(
        self,
        item: tuple[np.ndarray | None, list[TrackState], int],
        frame_idx: int,
        *,
        overwrite_full: bool,
    ) -> None:
        with self._cond:
            if self._stopped:
                return
            if not overwrite_full and self._pending is not None and self._pending[0] is not None:
                return
            self._pending = item
            self._last_prune_frame = int(frame_idx)
            self._cond.notify()

    def submit(self, frame_bgr: np.ndarray, tracks: Sequence[TrackState], frame_idx: int) -> None:
        """Queue latest frame snapshot without blocking or copying pixels when 0 tracks qualify."""
        with self._cond:
            if self._stopped:
                return
            # Coalesce bursts while a full-frame snapshot is already queued for the worker.
            if self._pending is not None and self._pending[0] is not None:
                return
            known_ids = set(self._states)
            last_prune = self._last_prune_frame

        eligible = len(tracks) > 0
        if eligible:
            precheck_fn = getattr(self._cascade, "has_eligible_candidates", None)
            if callable(precheck_fn):
                h, w = frame_bgr.shape[:2]
                eligible = bool(precheck_fn(tracks, (w, h), frame_idx=frame_idx))

        if eligible:
            with self._cond:
                if self._stopped or (self._pending is not None and self._pending[0] is not None):
                    return
            self._enqueue(
                (frame_bgr.copy(), list(tracks), int(frame_idx)),
                frame_idx,
                overwrite_full=True,
            )
            return

        if not known_ids or (int(frame_idx) - last_prune) < 15:
            return
        active_ids = {int(t.track_id) for t in tracks}
        if any(tid not in active_ids for tid in known_ids):
            self._enqueue((None, list(tracks), int(frame_idx)), frame_idx, overwrite_full=False)

    def wait_idle(self, timeout_sec: float = 2.0) -> bool:
        """Wait until pending and in-flight LPR work finishes."""
        import time

        deadline = time.monotonic() + max(timeout_sec, 0.0)
        with self._cond:
            while self._pending is not None or self._busy:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def latest_states(self) -> dict[int, TrackPlateState]:
        """Return latest confirmed/pending plate states snapshot without blocking."""
        with self._lock:
            return dict(self._states)

    def close(self, timeout_sec: float = 2.0) -> None:
        """Stop worker thread cleanly and drain any in-flight LPR task."""
        with self._cond:
            self._stopped = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=timeout_sec)
