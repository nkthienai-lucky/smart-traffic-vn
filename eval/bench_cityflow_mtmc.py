"""Real-world 4-camera CityFlow validation scene S02 MTMC benchmark."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval.bench_m9_reid_mtmc import _EvalBox, _evaluate_mtmc  # noqa: E402
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.mtmc.associator import (  # noqa: E402
    OfflineMtmcAssociator,
    OnlineMtmcAssociator,
    TrackletObservation,
)
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge  # noqa: E402
from traffic_vn.reid.attributes import extract_lab_color_descriptor  # noqa: E402
from traffic_vn.reid.embedder import NanoReIDEmbedder  # noqa: E402
from traffic_vn.reid.pooling import DualPrototypePooler  # noqa: E402
from traffic_vn.reid.quality_gate import LazyQualityGate  # noqa: E402
from traffic_vn.runtime.backends import create_tensor_runner  # noqa: E402
from traffic_vn.runtime.ingest import create_video_source  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    EdgeRuntimeBackend,
    MtmcConfig,
    PerspectiveTrackerConfig,
    ReidConfig,
)
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker  # noqa: E402

_S02_CAMS: tuple[str, ...] = ("c006", "c007", "c008", "c009")
_VEHICLE_CLASS_IDS: frozenset[int] = frozenset({0, 1, 2, 3, 4})


def parse_cam_timestamps(path: Path) -> dict[str, float]:
    """Parse CityFlow cam_timestamp file (`<cam> <offset_sec>`) into a dict."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing CityFlow timestamp file: {path}")
    offsets: dict[str, float] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid cam_timestamp line: {raw_line!r}")
        offsets[parts[0]] = float(parts[1])
    return offsets


def load_cityflow_gt(gt_path: Path, *, frame_step: int = 1) -> list[_EvalBox]:
    """Load MOT-CSV ground truth boxes filtered to sampled frame step (`(fid-1) % step == 0`)."""
    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing CityFlow GT file: {gt_path}")
    step = max(1, int(frame_step))
    boxes: list[_EvalBox] = []
    for raw_line in gt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        fid = int(float(parts[0]))
        if fid < 1 or (fid - 1) % step != 0:
            continue
        tid = int(float(parts[1]))
        x = float(parts[2])
        y = float(parts[3])
        w = float(parts[4])
        h = float(parts[5])
        if w <= 0.0 or h <= 0.0:
            continue
        boxes.append(_EvalBox(frame_id=fid, track_id=tid, xywh=(x, y, w, h)))
    return boxes


def is_inside_roi(
    xyxy: tuple[float, float, float, float],
    roi_mask: np.ndarray | None,
    *,
    threshold: int = 128,
) -> bool:
    """Return True if bottom-center anchor pixel lies inside foreground ROI mask."""
    if roi_mask is None:
        return True
    h, w = roi_mask.shape[:2]
    if h <= 0 or w <= 0:
        return True
    x1, _y1, x2, y2 = xyxy
    cx = min(w - 1, max(0, int(round(0.5 * (x1 + x2)))))
    cy = min(h - 1, max(0, int(round(y2))))
    val = int(roi_mask[cy, cx]) if roi_mask.ndim == 2 else int(roi_mask[cy, cx, 0])
    return val >= threshold


def parse_cityflow_homography(calib_path: Path) -> np.ndarray:
    """Parse a CityFlow calibration.txt `Homography matrix:` line into a 3x3 float64 matrix."""
    if not calib_path.is_file():
        raise FileNotFoundError(f"Missing CityFlow calibration file: {calib_path}")
    for raw_line in calib_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.lower().startswith("homography matrix:"):
            continue
        payload = line.split(":", 1)[1].strip()
        rows = [[float(tok) for tok in r.strip().split()] for r in payload.split(";") if r.strip()]
        mat = np.asarray(rows, dtype=np.float64)
        if mat.shape != (3, 3):
            raise ValueError(f"Expected 3x3 homography in {calib_path}, got {mat.shape}")
        if abs(float(np.linalg.det(mat))) < 1e-12:
            raise ValueError(f"Singular homography matrix in {calib_path}")
        return mat
    raise ValueError(f"Missing 'Homography matrix:' line in {calib_path}")


def project_pixel_to_gps(homography: np.ndarray, xy: tuple[float, float]) -> tuple[float, float]:
    """Invert CityFlow GPS->pixel homography to map pixel (u, v) to (lat, lon)."""
    h_inv = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    vec = h_inv @ np.array([float(xy[0]), float(xy[1]), 1.0], dtype=np.float64)
    if abs(float(vec[2])) < 1e-12:
        raise ValueError("Degenerate homography projection at w=0")
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


def gps_to_local_meters(
    lat: float,
    lon: float,
    *,
    ref_lat: float,
    ref_lon: float,
) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) delta to approximate local tangent (east_m, north_m)."""
    x_m = (float(lon) - float(ref_lon)) * 111_320.0 * math.cos(math.radians(float(ref_lat)))
    y_m = (float(lat) - float(ref_lat)) * 110_540.0
    return x_m, y_m


def compute_tracklet_pixel_displacement(points_px: Sequence[tuple[float, float]]) -> float:
    """Compute Euclidean pixel displacement between tracklet start and end anchors."""
    if len(points_px) < 2:
        return 0.0
    x0, y0 = points_px[0]
    x1, y1 = points_px[-1]
    return float(math.hypot(float(x1) - float(x0), float(y1) - float(y0)))


def subsample_world_samples(
    samples: Sequence[tuple[int, tuple[float, float]]],
    *,
    max_samples: int = 24,
) -> tuple[tuple[int, tuple[float, float]], ...]:
    """Reduce timestamped world positions to `max_samples` points spread over the whole track.

    Sample indices are evenly spaced and always include the first and the last observation.
    """
    n = len(samples)
    if n <= max_samples:
        return tuple(samples)
    idx = np.linspace(0, n - 1, num=max_samples).round().astype(int)
    return tuple(samples[i] for i in idx.tolist())


def embed_keyframes_batch(
    embedder: Any,
    crops: Sequence[np.ndarray],
    *,
    tta_hflip: bool = False,
) -> np.ndarray:
    """Compute Re-ID embeddings with optional horizontal-flip TTA L2-normalized average."""
    if not crops:
        return np.empty((0, int(getattr(embedder, "emb_dim", 512))), dtype=np.float32)
    embs = np.asarray(embedder.predict_batch(crops), dtype=np.float32)
    if not tta_hflip:
        return embs
    flipped = [crop[:, ::-1].copy() for crop in crops]
    embs_flip = np.asarray(embedder.predict_batch(flipped), dtype=np.float32)
    avg = 0.5 * (embs + embs_flip)
    norms = np.linalg.norm(avg, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (avg / norms).astype(np.float32)


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _build_intersection_topology(
    cams: Sequence[str],
    *,
    cam_homographies: Mapping[str, np.ndarray] | None = None,
    ref_gps: tuple[float, float] | None = None,
    mtmc_cfg: MtmcConfig | None = None,
    enable_world_overlap: bool = False,
) -> SpatioTemporalGraph:
    cam_set = set(cams)
    cfg = mtmc_cfg or MtmcConfig()
    centers_m: dict[str, tuple[float, float]] = {}
    if cam_homographies is not None and cams:
        if ref_gps is None:
            ref_gps = project_pixel_to_gps(cam_homographies[cams[0]], (960.0, 540.0))
        ref_lat, ref_lon = ref_gps
        for c in cams:
            if c in cam_homographies:
                lat, lon = project_pixel_to_gps(cam_homographies[c], (960.0, 540.0))
                centers_m[c] = gps_to_local_meters(lat, lon, ref_lat=ref_lat, ref_lon=ref_lon)

    overlap_pairs: set[tuple[str, str]] = (
        {(ca, cb) for ca in cams for cb in cams if ca != cb} if enable_world_overlap else set()
    )
    transitions: dict[tuple[str, str], TransitionEdge] = {}
    for ca in cams:
        for cb in cams:
            if ca == cb:
                continue
            if ca in centers_m and cb in centers_m:
                pa, pb = centers_m[ca], centers_m[cb]
                dist_m = round(math.hypot(pa[0] - pb[0], pa[1] - pb[1]), 2)
                mu_ms = round(max(2_500.0, (dist_m / 10.0) * 1000.0), 1)
                sigma_ms = round(max(10_000.0, 0.8 * mu_ms + 8_000.0), 1)
            else:
                dist_m = 50.0
                mu_ms = 15_000.0
                sigma_ms = 20_000.0
            transitions[(ca, cb)] = TransitionEdge(
                from_cam=ca,
                to_cam=cb,
                t_min_ms=0,
                t_max_ms=120_000,
                mu_ms=mu_ms,
                sigma_ms=sigma_ms,
                distance_m=dist_m,
            )
    return SpatioTemporalGraph(
        cameras=cam_set,
        overlap_pairs=overlap_pairs,
        transitions=transitions,
        cfg=cfg,
    )


def _eval_reid_candidate(
    *,
    label: str,
    reid_path: Path,
    reid_backend: EdgeRuntimeBackend,
    cams: Sequence[str],
    gt_per_cam: Mapping[str, Sequence[_EvalBox]],
    seq_lens: Mapping[str, int],
    raw_per_cam: Mapping[str, Sequence[tuple[int, int, str, tuple[float, float, float, float]]]],
    trk_times: Mapping[str, Mapping[int, tuple[int, int]]],
    trk_cls: Mapping[str, Mapping[int, str]],
    trk_keyframes: Mapping[
        str, Mapping[int, Sequence[tuple[np.ndarray, float, tuple[float, float]]]]
    ],
    trk_world_samples: Mapping[str, Mapping[int, Sequence[tuple[int, tuple[float, float]]]]]
    | None = None,
    topo: SpatioTemporalGraph,
    mtmc_cfg: MtmcConfig | None = None,
    offline_dist_threshold: float = 0.52,
    tta_hflip: bool = False,
    total_obs: int,
    selected_kf: int,
) -> dict[str, Any]:
    embedder = NanoReIDEmbedder(reid_path, backend=reid_backend, max_batch_size=32)
    embedder.warmup(1)

    observations: list[TrackletObservation] = []
    t_emb0 = time.perf_counter()
    for cam in cams:
        kf_items: list[tuple[int, np.ndarray, float, tuple[float, float]]] = []
        for tid, seq in trk_keyframes[cam].items():
            for crop, qual, pvis in seq:
                kf_items.append((tid, crop, qual, pvis))

        pooler = DualPrototypePooler(ReidConfig())
        for start in range(0, len(kf_items), 32):
            batch = kf_items[start : start + 32]
            crops = [item[1] for item in batch]
            embs = embed_keyframes_batch(embedder, crops, tta_hflip=tta_hflip)
            for (tid, crop, qual, pvis), emb in zip(batch, embs, strict=True):
                attr = extract_lab_color_descriptor(crop)
                pooler.add_observation(
                    tid,
                    emb,
                    quality=qual,
                    part_vis=pvis,
                    attr_hist=attr,
                )

        for tid, (t0, t1) in trk_times[cam].items():
            try:
                proto = pooler.get_prototype(tid)
            except KeyError:
                continue
            raw_ws = trk_world_samples[cam].get(tid, ()) if trk_world_samples is not None else ()
            ws_sub = subsample_world_samples(raw_ws, max_samples=24)
            world_mid = ws_sub[len(ws_sub) // 2][1] if ws_sub else None
            observations.append(
                TrackletObservation(
                    uid=f"{cam}:{tid}",
                    camera_id=cam,
                    track_id=tid,
                    class_name=trk_cls[cam][tid],
                    t_start_ms=t0,
                    t_end_ms=t1,
                    emb=proto.emb,
                    alt_emb=proto.alt_emb,
                    part_vis=proto.part_vis,
                    attr_hist=proto.attr_hist,
                    world_xy_m=world_mid,
                    world_samples=ws_sub,
                    quality=proto.mean_quality,
                )
            )
    embed_wall_ms = (time.perf_counter() - t_emb0) * 1000.0

    observations.sort(key=lambda o: (o.t_end_ms, o.camera_id, o.track_id))
    active_cfg = mtmc_cfg or MtmcConfig()

    online_assoc = OnlineMtmcAssociator(topo, active_cfg)
    online_uid_to_gid: dict[str, int] = {}
    assoc_lat_ms: list[float] = []
    t_on0 = time.perf_counter()
    for obs in observations:
        t_step0 = time.perf_counter()
        lk = online_assoc.associate(obs)
        assoc_lat_ms.append((time.perf_counter() - t_step0) * 1000.0)
        online_uid_to_gid[obs.uid] = int(lk.global_id.split("-")[1])
    online_wall_ms = (time.perf_counter() - t_on0) * 1000.0

    offline_assoc = OfflineMtmcAssociator(topo, active_cfg)
    t_off0 = time.perf_counter()
    off_links = offline_assoc.cluster(observations, dist_threshold=offline_dist_threshold)
    offline_wall_ms = (time.perf_counter() - t_off0) * 1000.0
    offline_uid_to_gid = {
        f"{lk.camera_id}:{lk.track_id}": int(lk.global_id.split("-")[1]) for lk in off_links
    }

    def _map_pred(uid_map: dict[str, int]) -> dict[str, list[_EvalBox]]:
        next_unlinked = 1_000_000
        per_cam: dict[str, list[_EvalBox]] = {c: [] for c in cams}
        local_fallback: dict[str, int] = {}
        for c in cams:
            for fid_1, tid, _cls, xywh in raw_per_cam[c]:
                uid = f"{c}:{tid}"
                gid = uid_map.get(uid)
                if gid is None:
                    gid = local_fallback.setdefault(uid, next_unlinked)
                    if gid == next_unlinked:
                        next_unlinked += 1
                per_cam[c].append(_EvalBox(frame_id=fid_1, track_id=gid, xywh=xywh))
        return per_cam

    res_on = _evaluate_mtmc(gt_per_cam, _map_pred(online_uid_to_gid), seq_lens)
    res_off = _evaluate_mtmc(gt_per_cam, _map_pred(offline_uid_to_gid), seq_lens)

    return {
        "label": label,
        "reid_model_path": str(reid_path),
        "reid_backend": reid_backend,
        "num_tracklets": len(observations),
        "reid_forward_passes": selected_kf,
        "reid_skip_ratio": round(1.0 - float(selected_kf) / float(max(1, total_obs)), 4),
        "embed_wall_ms": round(embed_wall_ms, 2),
        "online_assoc_total_ms": round(online_wall_ms, 2),
        "online_assoc_p95_ms": (
            round(float(np.percentile(assoc_lat_ms, 95)), 4) if assoc_lat_ms else 0.0
        ),
        "offline_assoc_total_ms": round(offline_wall_ms, 2),
        "online": res_on,
        "offline": res_off,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate All-Nano detector + tracker + Re-ID on CityFlow validation S02."
    )
    parser.add_argument(
        "--cityflow-dir",
        type=Path,
        default=Path("data/raw/cityflow"),
    )
    parser.add_argument(
        "--vehicle-engine",
        type=Path,
        default=Path("models/trt/yolo11n_vn_v4.fp16.engine"),
    )
    parser.add_argument(
        "--v1-reid-engine",
        type=Path,
        default=Path("models/trt/osnet_ain_x0_5_vn.fp16.engine"),
    )
    parser.add_argument(
        "--v2-reid-engine",
        type=Path,
        default=Path("models/trt/osnet_ain_x0_5_vn_v2.fp16.engine"),
    )
    parser.add_argument(
        "--v3-reid-engine",
        type=Path,
        default=None,
    )
    parser.add_argument("--frame-step", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=2500)
    parser.add_argument(
        "--min-displacement-m",
        type=float,
        default=0.0,
        help="Optional minimum calibrated world displacement (m) to filter static parked cars.",
    )
    parser.add_argument(
        "--also-moving-filter-m",
        type=float,
        default=None,
        help="If > 0, also run calibrated moving-vehicle filter at this meter threshold.",
    )
    parser.add_argument(
        "--enable-world-overlap",
        action="store_true",
        help="Compare baseline topology vs GPS-calibrated world overlap geometry.",
    )
    parser.add_argument(
        "--min-pixel-disp-px",
        type=float,
        default=0.0,
        help="Optional minimum image-space pixel displacement to filter static parked cars.",
    )
    parser.add_argument(
        "--reid-tta-hflip",
        action="store_true",
        help="Enable horizontal-flip TTA averaging for Re-ID keyframe crops.",
    )
    parser.add_argument(
        "--ablate-v3-tuning",
        action="store_true",
        help="Run dual motion filter (4.0m + 60px), TTA hflip, and v3 threshold ablation.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/m16_cityflow_s02_mtmc_benchmark.json"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    s02_dir = args.cityflow_dir / "validation" / "S02"
    offsets_sec = parse_cam_timestamps(args.cityflow_dir / "cam_timestamp" / "S02.txt")
    cam_homographies = {
        c: parse_cityflow_homography(s02_dir / c / "calibration.txt") for c in _S02_CAMS
    }
    ref_lat, ref_lon = project_pixel_to_gps(cam_homographies[_S02_CAMS[0]], (960.0, 540.0))

    det_runner = create_tensor_runner(args.vehicle_engine, "trt_fp16")
    detector = OnnxNanoDetector(
        runner=det_runner,
        model_name=args.vehicle_engine.stem,
        imgsz=(480, 832),
        conf_floor=0.15,
        iou_thres=0.55,
        conf_floor_by_class={0: 0.16, 1: 0.18, 2: 0.18, 3: 0.18, 4: 0.12, 5: 0.15},
        class_mode="canonical",
        traffic_postprocess=True,
        suppress_riders=True,
    )
    detector.warmup(2)

    gt_per_cam: dict[str, list[_EvalBox]] = {}
    seq_lens: dict[str, int] = {}
    raw_per_cam: dict[str, list[tuple[int, int, str, tuple[float, float, float, float]]]] = {}
    trk_times: dict[str, dict[int, tuple[int, int]]] = {}
    trk_cls: dict[str, dict[int, str]] = {}
    trk_keyframes: dict[str, dict[int, list[tuple[np.ndarray, float, tuple[float, float]]]]] = {}
    trk_world_samples: dict[str, dict[int, list[tuple[int, tuple[float, float]]]]] = {}
    trk_disp_m: dict[str, dict[int, float]] = {}
    trk_disp_px: dict[str, dict[int, float]] = {}
    total_obs = 0
    selected_kf = 0

    t_det0 = time.perf_counter()
    for cam in _S02_CAMS:
        cam_dir = s02_dir / cam
        roi_mask = cv2.imread(str(cam_dir / "roi.jpg"), cv2.IMREAD_GRAYSCALE)
        gt_all = load_cityflow_gt(cam_dir / "gt" / "gt.txt", frame_step=args.frame_step)
        src = create_video_source(cam_dir / "vdo.avi", ingest_kind="opencv")
        fps = max(1.0, float(src.fps))
        offset_ms = float(offsets_sec.get(cam, 0.0)) * 1000.0

        tracker = PerspectiveCBIoUTracker(
            PerspectiveTrackerConfig(
                effective_fps=fps / float(max(1, args.frame_step)),
                use_rust_core=True,
            )
        )
        qgate = LazyQualityGate(ReidConfig())
        cam_boxes: list[tuple[int, int, str, tuple[float, float, float, float]]] = []
        cam_times: dict[int, tuple[int, int]] = {}
        cam_cls: dict[int, str] = {}
        cam_kf: dict[int, list[tuple[np.ndarray, float, tuple[float, float]]]] = defaultdict(list)
        cam_ws: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)
        cam_anchors_m: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        cam_anchors_px: dict[int, list[tuple[float, float]]] = defaultdict(list)
        h_cam = cam_homographies[cam]
        max_seen_fid = 0

        with src:
            for fi, vf in enumerate(src):
                fid_1 = fi + 1
                if fid_1 > args.max_frames:
                    break
                max_seen_fid = fid_1
                if fi % max(1, args.frame_step) != 0:
                    continue
                fr = vf.frame_bgr
                ts_ms = int(round(offset_ms + fi * 1000.0 / fps))
                dets = [
                    d
                    for d in detector.predict(fr)
                    if d.class_id in _VEHICLE_CLASS_IDS and is_inside_roi(d.xyxy, roi_mask)
                ]
                trks = tracker.update(
                    dets,
                    frame_idx=fi,
                    ts_ms=ts_ms,
                    frame_wh=(src.width, src.height),
                )
                for tr in trks:
                    if tr.time_since_update > 0 or not is_inside_roi(tr.xyxy, roi_mask):
                        continue
                    tid = int(tr.track_id)
                    x1, y1, x2, y2 = tr.xyxy
                    cam_boxes.append(
                        (
                            fid_1,
                            tid,
                            CANONICAL_CLASSES[int(tr.class_id)],
                            (x1, y1, x2 - x1, y2 - y1),
                        )
                    )
                    if tid not in cam_times:
                        cam_times[tid] = (ts_ms, ts_ms)
                    else:
                        cam_times[tid] = (cam_times[tid][0], ts_ms)
                    cam_cls[tid] = CANONICAL_CLASSES[int(tr.class_id)]
                    lat_i, lon_i = project_pixel_to_gps(h_cam, (0.5 * (x1 + x2), y2))
                    xy_m = gps_to_local_meters(lat_i, lon_i, ref_lat=ref_lat, ref_lon=ref_lon)
                    cam_anchors_px[tid].append((0.5 * (x1 + x2), y2))
                    if tid not in cam_anchors_m:
                        cam_anchors_m[tid] = (xy_m, xy_m)
                    else:
                        cam_anchors_m[tid] = (cam_anchors_m[tid][0], xy_m)
                    if y2 >= 0.42 * float(src.height):
                        cam_ws[tid].append((ts_ms, xy_m))

                cands = qgate.select(fr, trks, frame_idx=fi, ts_ms=ts_ms)
                for c in cands:
                    x1_i = max(0, int(c.xyxy[0]))
                    y1_i = max(0, int(c.xyxy[1]))
                    x2_i = min(fr.shape[1], int(c.xyxy[2]))
                    y2_i = min(fr.shape[0], int(c.xyxy[3]))
                    if x2_i <= x1_i or y2_i <= y1_i:
                        continue
                    crop = fr[y1_i:y2_i, x1_i:x2_i].copy()
                    cam_kf[c.track_id].append((crop, float(c.quality), c.part_vis))

        total_obs += qgate.total_track_observations
        selected_kf += qgate.selected_keyframes
        seq_lens[cam] = max_seen_fid
        gt_per_cam[cam] = [b for b in gt_all if b.frame_id <= max_seen_fid]
        raw_per_cam[cam] = cam_boxes
        trk_times[cam] = cam_times
        trk_cls[cam] = cam_cls
        trk_keyframes[cam] = cam_kf
        trk_world_samples[cam] = cam_ws
        trk_disp_m[cam] = {
            tid: math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for tid, (p0, p1) in cam_anchors_m.items()
        }
        trk_disp_px[cam] = {
            tid: compute_tracklet_pixel_displacement(pts) for tid, pts in cam_anchors_px.items()
        }

    det_trk_wall_ms = (time.perf_counter() - t_det0) * 1000.0
    topo_base = _build_intersection_topology(
        _S02_CAMS,
        cam_homographies=cam_homographies,
        ref_gps=(ref_lat, ref_lon),
        enable_world_overlap=False,
    )
    overlap_cfg = MtmcConfig(
        d_max_nominal_m={
            "motorbike": 12.0,
            "car": 14.0,
            "bus": 16.0,
            "truck": 16.0,
            "bicycle": 12.0,
            "person": 10.0,
        },
        d_max_occluded_m={
            "motorbike": 16.0,
            "car": 18.0,
            "bus": 20.0,
            "truck": 20.0,
            "bicycle": 16.0,
            "person": 14.0,
        },
    )
    topo_overlap = _build_intersection_topology(
        _S02_CAMS,
        cam_homographies=cam_homographies,
        ref_gps=(ref_lat, ref_lon),
        mtmc_cfg=overlap_cfg,
        enable_world_overlap=True,
    )

    candidate_specs: list[tuple[str, Path]] = [
        ("osnet_v1_m9_trt_fp16", args.v1_reid_engine),
        ("osnet_v2_m14b_trt_fp16", args.v2_reid_engine),
    ]
    if args.v3_reid_engine is not None:
        candidate_specs.append(("osnet_v3_m18_trt_fp16", args.v3_reid_engine))

    def _run_for_min_disp(
        min_disp: float,
        *,
        min_disp_px: float = 0.0,
        use_overlap: bool = False,
        tta_hflip: bool = False,
        tau_visual: float | None = None,
        offline_dist_threshold: float = 0.52,
    ) -> dict[str, Any]:
        if min_disp <= 0.0 and min_disp_px <= 0.0:
            f_raw = raw_per_cam
            f_times = trk_times
            f_cls = trk_cls
            f_kf = trk_keyframes
            f_ws = trk_world_samples
        else:
            keep_tids = {
                c: {
                    tid
                    for tid, d_m in trk_disp_m[c].items()
                    if (min_disp <= 0.0 or d_m >= min_disp)
                    and (min_disp_px <= 0.0 or trk_disp_px[c].get(tid, 0.0) >= min_disp_px)
                }
                for c in _S02_CAMS
            }
            f_raw = {c: [b for b in raw_per_cam[c] if b[1] in keep_tids[c]] for c in _S02_CAMS}
            f_times = {
                c: {t: v for t, v in trk_times[c].items() if t in keep_tids[c]} for c in _S02_CAMS
            }
            f_cls = {
                c: {t: v for t, v in trk_cls[c].items() if t in keep_tids[c]} for c in _S02_CAMS
            }
            f_kf = {
                c: {t: v for t, v in trk_keyframes[c].items() if t in keep_tids[c]}
                for c in _S02_CAMS
            }
            f_ws = {
                c: {t: v for t, v in trk_world_samples[c].items() if t in keep_tids[c]}
                for c in _S02_CAMS
            }
        active_cfg = overlap_cfg if use_overlap else MtmcConfig()
        if tau_visual is not None:
            active_cfg = active_cfg.model_copy(update={"tau_visual": float(tau_visual)})
        active_topo = (
            _build_intersection_topology(
                _S02_CAMS,
                cam_homographies=cam_homographies,
                ref_gps=(ref_lat, ref_lon),
                mtmc_cfg=active_cfg,
                enable_world_overlap=use_overlap,
            )
            if tau_visual is not None
            else (topo_overlap if use_overlap else topo_base)
        )
        out_map: dict[str, Any] = {}
        for label, path in candidate_specs:
            out_map[label] = _eval_reid_candidate(
                label=label,
                reid_path=path,
                reid_backend="trt_fp16",
                cams=_S02_CAMS,
                gt_per_cam=gt_per_cam,
                seq_lens=seq_lens,
                raw_per_cam=f_raw,
                trk_times=f_times,
                trk_cls=f_cls,
                trk_keyframes=f_kf,
                trk_world_samples=f_ws if use_overlap else None,
                topo=active_topo,
                mtmc_cfg=active_cfg,
                offline_dist_threshold=offline_dist_threshold,
                tta_hflip=tta_hflip,
                total_obs=total_obs,
                selected_kf=selected_kf,
            )
        return out_map

    models_out = _run_for_min_disp(
        float(args.min_displacement_m),
        min_disp_px=float(args.min_pixel_disp_px),
        use_overlap=False,
        tta_hflip=bool(args.reid_tta_hflip),
    )
    moving_filtered_out: dict[str, Any] | None = None
    if args.also_moving_filter_m is not None and float(args.also_moving_filter_m) > 0.0:
        moving_filtered_out = _run_for_min_disp(
            float(args.also_moving_filter_m),
            min_disp_px=float(args.min_pixel_disp_px),
            use_overlap=False,
            tta_hflip=bool(args.reid_tta_hflip),
        )
    overlap_unfiltered_out: dict[str, Any] | None = None
    overlap_moving_out: dict[str, Any] | None = None
    if args.enable_world_overlap:
        overlap_unfiltered_out = _run_for_min_disp(
            float(args.min_displacement_m),
            min_disp_px=float(args.min_pixel_disp_px),
            use_overlap=True,
            tta_hflip=bool(args.reid_tta_hflip),
        )
        if args.also_moving_filter_m is not None and float(args.also_moving_filter_m) > 0.0:
            overlap_moving_out = _run_for_min_disp(
                float(args.also_moving_filter_m),
                min_disp_px=float(args.min_pixel_disp_px),
                use_overlap=True,
                tta_hflip=bool(args.reid_tta_hflip),
            )
    v3_ablation_out: dict[str, Any] | None = None
    if args.ablate_v3_tuning:
        v3_ablation_out = {
            "dual_filter_4m_60px_default": _run_for_min_disp(
                4.0,
                min_disp_px=60.0,
                use_overlap=True,
                tta_hflip=False,
            ),
            "dual_filter_4m_60px_tta_hflip": _run_for_min_disp(
                4.0,
                min_disp_px=60.0,
                use_overlap=True,
                tta_hflip=True,
            ),
            "dual_filter_4m_60px_tta_calibrated_thresholds": _run_for_min_disp(
                4.0,
                min_disp_px=60.0,
                use_overlap=True,
                tta_hflip=True,
                tau_visual=0.28,
                offline_dist_threshold=0.58,
            ),
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "dataset": "CityFlow validation/S02 (4-camera intersection; no CityFlow training data)",
        "cameras": list(_S02_CAMS),
        "frame_step": args.frame_step,
        "min_displacement_m": float(args.min_displacement_m),
        "seq_lengths": seq_lens,
        "gt_boxes_sampled": sum(len(v) for v in gt_per_cam.values()),
        "total_tracklets_unfiltered": sum(len(v) for v in trk_times.values()),
        "camera_distances_m": {
            f"{a}->{b}": edge.distance_m
            for (a, b), edge in sorted(topo_overlap.transitions.items())
        },
        "vehicle_detector_engine": str(args.vehicle_engine),
        "det_and_track_wall_ms": round(det_trk_wall_ms, 2),
        "models": models_out,
    }
    if moving_filtered_out is not None:
        payload["calibrated_moving_filter_m"] = float(args.also_moving_filter_m)
        payload["models_moving_filtered"] = moving_filtered_out
    if overlap_unfiltered_out is not None:
        payload["models_world_overlap_unfiltered"] = overlap_unfiltered_out
    if overlap_moving_out is not None:
        payload["models_world_overlap_moving_filtered"] = overlap_moving_out
    if v3_ablation_out is not None:
        payload["v3_dual_filter_tta_ablation"] = v3_ablation_out
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
