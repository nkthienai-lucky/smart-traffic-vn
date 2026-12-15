"""Homography calibration, CV_CALIB_001 degeneracy checks, and Jacobian far-field guard."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import yaml
from pydantic import ValidationError

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import BBoxXyxy, CameraCalibrationConfig, Point2D, SpeedRejectReason

_MIN_DEPTH_EPS = 1e-6
_MIN_IMG_TRI_AREA_NORM = 1e-4
_MIN_WORLD_TRI_AREA_M2 = 1e-2
_MIN_DET_NORM = 1e-9


def load_camera_config(yaml_path: str | Path) -> CameraCalibrationConfig:
    """Load and strictly validate a per-camera YAML configuration file."""
    path = Path(yaml_path)
    if not path.is_file():
        raise AppError(
            ErrorCode.CV_CALIB_001,
            f"Camera calibration YAML not found: {path}",
            details={"yaml_path": str(path)},
        )
    try:
        raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise ValueError(f"Expected mapping root in {path}, got {type(raw_data).__name__}")
        return CameraCalibrationConfig.model_validate(raw_data)
    except (OSError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise AppError(
            ErrorCode.CV_CALIB_001,
            f"Invalid camera calibration YAML {path}: {exc}",
            details={"yaml_path": str(path)},
        ) from exc


def as_polygon_array(polygon: Sequence[tuple[float, float]] | np.ndarray) -> np.ndarray:
    """Return contiguous `(-1, 1, 2)` float32 contour array suitable for OpenCV pointPolygonTest."""
    if (
        isinstance(polygon, np.ndarray)
        and polygon.dtype == np.float32
        and polygon.ndim == 3
        and polygon.shape[1:] == (1, 2)
    ):
        return polygon
    return np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))


def polygon_bbox(poly: Sequence[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    """Return axis-aligned `(min_x, min_y, max_x, max_y)` for a polygon sequence."""
    if not poly:
        return None
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_polygon_pts(
    u: float,
    v: float,
    poly: Sequence[tuple[float, float]],
    bbox: tuple[float, float, float, float] | None = None,
) -> bool:
    """Fast pure-Python ray-casting point-in-polygon with AABB reject and boundary tolerance."""
    n = len(poly)
    if n < 3:
        return False
    if bbox is not None and (u < bbox[0] or u > bbox[2] or v < bbox[1] or v > bbox[3]):
        return False
    inside = False
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        # Check exact boundary / vertex inclusion matching cv2.pointPolygonTest >= 0.
        dx = x2 - x1
        dy = y2 - y1
        if (
            min(x1, x2) - 1e-9 <= u <= max(x1, x2) + 1e-9
            and min(y1, y2) - 1e-9 <= v <= max(y1, y2) + 1e-9
            and abs((u - x1) * dy - (v - y1) * dx) <= 1e-7 * (abs(dx) + abs(dy) + 1.0)
        ):
            return True
        if (y1 > v) != (y2 > v):
            x_inter = (x2 - x1) * (v - y1) / (y2 - y1) + x1
            if u < x_inter:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def point_in_polygon(
    pt: tuple[float, float],
    polygon: Sequence[tuple[float, float]] | np.ndarray,
) -> bool:
    """Return True if a 2D point lies inside or on the boundary of a polygon."""
    if len(polygon) < 3:
        return False
    poly_arr = as_polygon_array(polygon)
    return float(cv2.pointPolygonTest(poly_arr, (float(pt[0]), float(pt[1])), False)) >= 0.0


def _triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5)


def _is_quad_non_degenerate(
    img_quad: np.ndarray,
    world_quad: np.ndarray,
) -> bool:
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        if _triangle_area(img_quad[i], img_quad[j], img_quad[k]) <= _MIN_IMG_TRI_AREA_NORM:
            return False
        if _triangle_area(world_quad[i], world_quad[j], world_quad[k]) <= _MIN_WORLD_TRI_AREA_M2:
            return False
    return True


def _has_general_position(img_norm_pts: np.ndarray, world_pts: np.ndarray) -> bool:
    n_pts = int(img_norm_pts.shape[0])
    if n_pts < 4:
        return False
    if n_pts == 4:
        return _is_quad_non_degenerate(img_norm_pts, world_pts)
    for combo in itertools.islice(itertools.combinations(range(n_pts), 4), 256):
        idx = list(combo)
        if _is_quad_non_degenerate(img_norm_pts[idx], world_pts[idx]):
            return True
    return False


def _hartley_normalize_matrix(pts: np.ndarray) -> np.ndarray:
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    dists = np.hypot(shifted[:, 0], shifted[:, 1])
    mean_dist = float(np.mean(dists))
    if not np.isfinite(mean_dist) or mean_dist <= 1e-9:
        raise AppError(
            ErrorCode.CV_CALIB_001,
            "Degenerate calibration points with near-zero spread during Hartley normalization",
            details={"mean_dist": mean_dist},
        )
    scale = float(np.sqrt(2.0) / mean_dist)
    return np.array(
        [
            [scale, 0.0, -scale * float(centroid[0])],
            [0.0, scale, -scale * float(centroid[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


class HomographyProjector:
    """Validated pixel-to-ground Homography projector with Jacobian far-field guard."""

    def __init__(
        self,
        config: CameraCalibrationConfig,
        frame_width: int,
        frame_height: int,
    ) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise AppError(
                ErrorCode.CV_CALIB_001,
                f"Invalid frame dimensions ({frame_width}x{frame_height})",
                details={"frame_width": frame_width, "frame_height": frame_height},
            )
        self.config = config
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self._scale_to_ref_x = float(frame_width) / float(config.reference_width)
        self._scale_to_ref_y = float(frame_height) / float(config.reference_height)

        img_norm = np.array([c.image_norm for c in config.correspondences], dtype=np.float64)
        world_m = np.array([c.world_m for c in config.correspondences], dtype=np.float64)

        if not _has_general_position(img_norm, world_m):
            raise AppError(
                ErrorCode.CV_CALIB_001,
                f"Collinear or degenerate homography points for {config.camera_id!r}",
                details={"camera_id": config.camera_id, "num_points": int(img_norm.shape[0])},
            )

        src_px = img_norm.copy()
        src_px[:, 0] *= float(self.frame_width)
        src_px[:, 1] *= float(self.frame_height)

        h_raw, _ = cv2.findHomography(src_px, world_m, method=0)
        if h_raw is None or h_raw.shape != (3, 3) or not np.all(np.isfinite(h_raw)):
            raise AppError(
                ErrorCode.CV_CALIB_001,
                f"cv2.findHomography failed to solve valid matrix for {config.camera_id!r}",
                details={"camera_id": config.camera_id},
            )

        h_mat = np.asarray(h_raw, dtype=np.float64)
        # Canonicalize projective sign (H ~ -H) since forward cameras yield w' < 0 when h22=1.
        w_primes = h_mat[2, 0] * src_px[:, 0] + h_mat[2, 1] * src_px[:, 1] + h_mat[2, 2]
        if float(np.median(w_primes)) < 0.0:
            h_mat = -h_mat
            w_primes = -w_primes

        if not bool(np.all(w_primes > _MIN_DEPTH_EPS)):
            raise AppError(
                ErrorCode.CV_CALIB_001,
                f"Homography straddles horizon across points for {config.camera_id!r}",
                details={
                    "camera_id": config.camera_id,
                    "min_w_prime": float(np.min(w_primes)),
                },
            )

        t_img = _hartley_normalize_matrix(src_px)
        t_world = _hartley_normalize_matrix(world_m)
        h_norm = t_world @ h_mat @ np.linalg.inv(t_img)
        frob = float(np.linalg.norm(h_norm, ord="fro"))
        if not np.isfinite(frob) or frob <= 1e-12:
            raise AppError(
                ErrorCode.CV_CALIB_001,
                f"Near-zero normalized Homography for {config.camera_id!r}",
                details={"camera_id": config.camera_id},
            )
        h_norm /= frob
        det_norm = float(np.linalg.det(h_norm))
        cond_norm = float(np.linalg.cond(h_norm))
        if (
            not np.isfinite(det_norm)
            or abs(det_norm) <= _MIN_DET_NORM
            or not np.isfinite(cond_norm)
            or cond_norm > float(config.max_cond_number)
        ):
            raise AppError(
                ErrorCode.CV_CALIB_001,
                (
                    f"Ill-conditioned Homography for {config.camera_id!r}: "
                    f"cond={cond_norm:.2f}, det={det_norm:.3e}"
                ),
                details={
                    "camera_id": config.camera_id,
                    "cond_norm": cond_norm,
                    "det_norm": det_norm,
                    "max_cond_number": config.max_cond_number,
                },
            )

        pred_x = (h_mat[0, 0] * src_px[:, 0] + h_mat[0, 1] * src_px[:, 1] + h_mat[0, 2]) / w_primes
        pred_y = (h_mat[1, 0] * src_px[:, 0] + h_mat[1, 1] * src_px[:, 1] + h_mat[1, 2]) / w_primes
        errors = np.hypot(pred_x - world_m[:, 0], pred_y - world_m[:, 1])
        reproj_rmse = float(np.sqrt(np.mean(errors * errors)))
        if not np.isfinite(reproj_rmse) or reproj_rmse > float(config.max_reproj_rmse_m):
            raise AppError(
                ErrorCode.CV_CALIB_001,
                (
                    f"Homography reprojection RMSE {reproj_rmse:.4f}m "
                    f"exceeds cap {config.max_reproj_rmse_m}m"
                ),
                details={
                    "camera_id": config.camera_id,
                    "reproj_rmse_m": reproj_rmse,
                    "max_reproj_rmse_m": config.max_reproj_rmse_m,
                },
            )

        self._h = h_mat
        self._h00 = float(h_mat[0, 0])
        self._h01 = float(h_mat[0, 1])
        self._h02 = float(h_mat[0, 2])
        self._h10 = float(h_mat[1, 0])
        self._h11 = float(h_mat[1, 1])
        self._h12 = float(h_mat[1, 2])
        self._h20 = float(h_mat[2, 0])
        self._h21 = float(h_mat[2, 1])
        self._h22 = float(h_mat[2, 2])
        self.cond_norm = cond_norm
        self.reproj_rmse_m = reproj_rmse
        self._speed_roi_pts: tuple[tuple[float, float], ...] = tuple(
            (pt[0] * float(self.frame_width), pt[1] * float(self.frame_height))
            for pt in config.speed_roi_norm
        )
        self._speed_roi_px: list[tuple[float, float]] = list(self._speed_roi_pts)
        self._speed_roi_bbox = polygon_bbox(self._speed_roi_pts)
        self._speed_roi_arr: np.ndarray = (
            as_polygon_array(self._speed_roi_px)
            if len(self._speed_roi_px) >= 3
            else np.empty((0, 1, 2), dtype=np.float32)
        )

    @property
    def matrix(self) -> np.ndarray:
        """Return a read-only copy of the canonicalized 3x3 pixel-to-world Homography."""
        return self._h.copy()

    @staticmethod
    def footpoint_from_xyxy(xyxy: BBoxXyxy) -> Point2D:
        """Return bottom-center ground contact pixel point ((x1+x2)/2, y2)."""
        x1, _, x2, y2 = xyxy
        return (float((x1 + x2) * 0.5), float(y2))

    def pixel_to_world(self, u: float, v: float) -> Point2D | None:
        """Project pixel (u, v) to ground plane (X_m, Y_m) or None if behind horizon."""
        w_prime = self._h20 * u + self._h21 * v + self._h22
        if not math.isfinite(w_prime) or w_prime <= _MIN_DEPTH_EPS:
            return None
        inv_w = 1.0 / w_prime
        x_m = (self._h00 * u + self._h01 * v + self._h02) * inv_w
        y_m = (self._h10 * u + self._h11 * v + self._h12) * inv_w
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            return None
        return (x_m, y_m)

    def _project_and_jacobian(self, u: float, v: float) -> tuple[Point2D, float] | None:
        w_prime = self._h20 * u + self._h21 * v + self._h22
        if not math.isfinite(w_prime) or w_prime <= _MIN_DEPTH_EPS:
            return None
        inv_w = 1.0 / w_prime
        x_m = (self._h00 * u + self._h01 * v + self._h02) * inv_w
        y_m = (self._h10 * u + self._h11 * v + self._h12) * inv_w
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            return None
        a = (self._h00 - x_m * self._h20) * inv_w
        b = (self._h01 - x_m * self._h21) * inv_w
        c = (self._h10 - y_m * self._h20) * inv_w
        d = (self._h11 - y_m * self._h21) * inv_w
        # Exact largest singular value of 2x2 matrix [[a, b], [c, d]] via tr/det of J^T J.
        p = a * a + c * c
        q = b * b + d * d
        r = a * b + c * d
        disc = math.hypot(p - q, 2.0 * r)
        sigma_max = math.sqrt(max(0.0, 0.5 * (p + q + disc)))
        if not math.isfinite(sigma_max):
            return None
        return ((x_m, y_m), sigma_max)

    def local_meters_per_pixel(self, u: float, v: float) -> float | None:
        """Compute worst-case local scale (m / active-frame-px) via Jacobian spectral norm."""
        res = self._project_and_jacobian(u, v)
        return res[1] if res is not None else None

    def is_in_speed_roi(self, u: float, v: float) -> bool:
        """Return True if pixel lies in speed_roi_norm (or True if no ROI configured)."""
        if len(self._speed_roi_pts) < 3:
            return True
        return point_in_polygon_pts(u, v, self._speed_roi_pts, self._speed_roi_bbox)

    def evaluate_point(
        self,
        u: float,
        v: float,
        *,
        max_meters_per_pixel: float | None = None,
    ) -> tuple[Point2D | None, float | None, bool, SpeedRejectReason | None]:
        """Project footpoint, verify ROI + ref-scaled Jacobian scale, and return reject reason."""
        in_roi = self.is_in_speed_roi(u, v)
        res = self._project_and_jacobian(u, v)
        if res is None:
            return (None, None, in_roi, "behind_horizon")
        world_xy, sigma_max = res
        if not in_roi:
            return (world_xy, sigma_max, False, "outside_roi")
        cap = (
            float(max_meters_per_pixel)
            if max_meters_per_pixel is not None
            else float(self.config.speed.max_meters_per_pixel)
        )
        # Convert active-frame sigma_max (m/active-px) into reference-resolution m/ref-px.
        sigma_ref = sigma_max * min(self._scale_to_ref_x, self._scale_to_ref_y)
        if sigma_ref > cap:
            return (world_xy, sigma_max, True, "far_field_jacobian")
        return (world_xy, sigma_max, True, None)
