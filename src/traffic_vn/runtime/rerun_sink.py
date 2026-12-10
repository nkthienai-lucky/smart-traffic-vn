"""Headless Rerun (.rrd) spatial-temporal telemetry and overlay sink."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rerun as rr

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import AnalyticsFrameResult, TrackPlateState, TrackState


class RerunTrafficSink:
    """Isolated per-instance Rerun RecordingStream writing compact JPEG-compressed .rrd files."""

    def __init__(
        self,
        rrd_path: str | Path,
        *,
        app_id: str = "smart-traffic-vn",
        image_stride: int = 2,
        max_width: int = 960,
        jpeg_quality: int = 75,
    ) -> None:
        self.rrd_path = Path(rrd_path)
        self.rrd_path.parent.mkdir(parents=True, exist_ok=True)
        self._image_stride = max(1, int(image_stride))
        self._max_width = max(64, int(max_width))
        self._jpeg_quality = int(np.clip(jpeg_quality, 30, 95))

        self._rec: Any = rr.RecordingStream(app_id)
        self._rec.save(str(self.rrd_path))
        self._closed = False

    def __enter__(self) -> RerunTrafficSink:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def log_frame(
        self,
        *,
        frame_bgr: np.ndarray,
        frame_idx: int,
        ts_ms: int,
        tracks: Sequence[TrackState],
        plate_states: dict[int, TrackPlateState],
        analytics: AnalyticsFrameResult,
        fps: float,
    ) -> None:
        """Record downscaled JPEG frame, 2D boxes, ground points, and scalar metrics."""
        if self._closed:
            return
        self._rec.set_time("frame", sequence=int(frame_idx))
        self._rec.set_time("time_sec", duration=float(ts_ms) / 1000.0)

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(self._max_width) / float(max(1, w)))

        if frame_idx % self._image_stride == 0:
            if scale < 0.999:
                new_wh = (max(2, round(w * scale)), max(2, round(h * scale)))
                resized = cv2.resize(frame_bgr, new_wh, interpolation=cv2.INTER_AREA)
            else:
                resized = frame_bgr
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            self._rec.log(
                "camera/image",
                rr.Image(rgb).compress(jpeg_quality=self._jpeg_quality),
            )

        if tracks:
            mins: list[list[float]] = []
            sizes: list[list[float]] = []
            labels: list[str] = []
            class_ids: list[int] = []
            for tr in tracks:
                x1, y1, x2, y2 = tr.xyxy
                mins.append([x1 * scale, y1 * scale])
                sizes.append([max(1.0, (x2 - x1) * scale), max(1.0, (y2 - y1) * scale)])
                cls_name = CANONICAL_CLASSES[int(tr.class_id)]
                sp = analytics.speeds.get(tr.track_id)
                sp_txt = f" {sp.speed_kmh:.0f}km/h" if sp and sp.speed_kmh is not None else ""
                ps = plate_states.get(tr.track_id)
                pl_txt = f" [{ps.plate_text}]" if ps and ps.status == "CONFIRMED" else ""
                labels.append(f"#{tr.track_id} {cls_name}{sp_txt}{pl_txt}")
                class_ids.append(int(tr.class_id))
            self._rec.log(
                "camera/tracks",
                rr.Boxes2D(
                    mins=mins,
                    sizes=sizes,
                    labels=labels,
                    class_ids=class_ids,
                ),
            )

        world_pts = [
            [s.world_xy_m[0], s.world_xy_m[1]]
            for s in analytics.speeds.values()
            if s.world_xy_m is not None
        ]
        if world_pts:
            self._rec.log("world/positions_m", rr.Points2D(positions=world_pts))

        total_flow = sum(
            cnt
            for dir_map in analytics.flow_totals.values()
            for cls_map in dir_map.values()
            for cnt in cls_map.values()
        )
        self._rec.log("metrics/fps", rr.Scalars(fps))
        self._rec.log("metrics/active_tracks", rr.Scalars(float(len(tracks))))
        self._rec.log("metrics/total_flow", rr.Scalars(float(total_flow)))
        if analytics.new_violations:
            self._rec.log(
                "metrics/new_violations", rr.Scalars(float(len(analytics.new_violations)))
            )

    def close(self) -> None:
        """Flush and disconnect Rerun recording stream."""
        if not self._closed:
            self._closed = True
            self._rec.flush()
            self._rec.disconnect()
