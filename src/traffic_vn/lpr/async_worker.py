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
        self._pending: tuple[np.ndarray, list[TrackState], int] | None = None
        self._states: dict[int, TrackPlateState] = {}
        self._busy = False
        self._stopped = False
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

    def submit(self, frame_bgr: np.ndarray, tracks: Sequence[TrackState], frame_idx: int) -> None:
        """Queue latest frame snapshot without blocking caller (drops stale queued frame)."""
        if self._stopped or len(tracks) == 0:
            return
        with self._cond:
            self._pending = (frame_bgr.copy(), list(tracks), int(frame_idx))
            self._cond.notify()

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
