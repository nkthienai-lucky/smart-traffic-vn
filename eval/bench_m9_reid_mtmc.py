"""M9 Re-ID & MTMC Benchmark: OSNet-AIN x0.5, Rust SIMD Gallery, Synthehicle & VN LPR-MTMC."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval.trackeval_shim import import_trackeval  # noqa: E402
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr  # noqa: E402
from traffic_vn.lpr.pipeline import LprCascade  # noqa: E402
from traffic_vn.mtmc.associator import (  # noqa: E402
    OfflineMtmcAssociator,
    OnlineMtmcAssociator,
    TrackletObservation,
)
from traffic_vn.mtmc.gallery import StreamingVectorGallery  # noqa: E402
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge  # noqa: E402
from traffic_vn.reid.attributes import extract_lab_color_descriptor  # noqa: E402
from traffic_vn.reid.embedder import NanoReIDEmbedder  # noqa: E402
from traffic_vn.reid.pooling import DualPrototypePooler  # noqa: E402
from traffic_vn.reid.quality_gate import LazyQualityGate  # noqa: E402
from traffic_vn.runtime.backends import create_tensor_runner  # noqa: E402
from traffic_vn.runtime.ingest import create_video_source  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    MtmcConfig,
    PerspectiveTrackerConfig,
    ReidConfig,
    TrackPlateState,
)
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker  # noqa: E402


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


@dataclass(frozen=True, slots=True)
class _EvalBox:
    frame_id: int
    track_id: int
    xywh: tuple[float, float, float, float]


def _box_iou_mat(gt_boxes: Sequence[_EvalBox], pred_boxes: Sequence[_EvalBox]) -> np.ndarray:
    g = np.asarray([b.xywh for b in gt_boxes], dtype=np.float64)
    p = np.asarray([b.xywh for b in pred_boxes], dtype=np.float64)
    gx1, gy1, gx2, gy2 = g[:, 0:1], g[:, 1:2], g[:, 0:1] + g[:, 2:3], g[:, 1:2] + g[:, 3:4]
    px1, py1, px2, py2 = (
        p[:, 0][None, :],
        p[:, 1][None, :],
        (p[:, 0] + p[:, 2])[None, :],
        (p[:, 1] + p[:, 3])[None, :],
    )
    iw = np.maximum(0.0, np.minimum(gx2, px2) - np.maximum(gx1, px1))
    ih = np.maximum(0.0, np.minimum(gy2, py2) - np.maximum(gy1, py1))
    inter = iw * ih
    union = (g[:, 2:3] * g[:, 3:4]) + (p[:, 2] * p[:, 3])[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _evaluate_mtmc(
    gt_per_cam: Mapping[str, Sequence[_EvalBox]],
    pred_per_cam: Mapping[str, Sequence[_EvalBox]],
    seq_lengths: Mapping[str, int],
) -> dict[str, Any]:
    gt_frames: dict[str, dict[int, list[_EvalBox]]] = {c: defaultdict(list) for c in seq_lengths}
    pred_frames: dict[str, dict[int, list[_EvalBox]]] = {c: defaultdict(list) for c in seq_lengths}
    total_gt = 0
    total_pred = 0
    for c, slen in seq_lengths.items():
        for b in gt_per_cam.get(c, ()):
            if 1 <= b.frame_id <= slen:
                gt_frames[c][b.frame_id].append(b)
                total_gt += 1
        for b in pred_per_cam.get(c, ()):
            if 1 <= b.frame_id <= slen:
                pred_frames[c][b.frame_id].append(b)
                total_pred += 1

    offsets: dict[str, int] = {}
    cursor = 0
    for c in sorted(seq_lengths):
        offsets[c] = cursor
        cursor += seq_lengths[c]

    cooccur: dict[tuple[int, int], int] = defaultdict(int)
    gt_ids_s: set[int] = set()
    pred_ids_s: set[int] = set()
    last_matched: dict[int, tuple[int, str]] = {}
    tp = fp = fn = within_idsw = cross_idsw = 0

    for c in sorted(seq_lengths):
        cgt, cpred = gt_frames[c], pred_frames[c]
        for f in sorted(set(cgt) | set(cpred)):
            gl = cgt.get(f, [])
            pl = cpred.get(f, [])
            for b in gl:
                gt_ids_s.add(b.track_id)
            for b in pl:
                pred_ids_s.add(b.track_id)
            if not gl:
                fp += len(pl)
                continue
            if not pl:
                fn += len(gl)
                continue
            iou = _box_iou_mat(gl, pl)
            cost = np.where(iou >= 0.5, 1.0 - iou, 1e6)
            ri, ci = linear_sum_assignment(cost)
            pairs = [
                (int(r), int(c_i)) for r, c_i in zip(ri, ci, strict=True) if iou[r, c_i] >= 0.5
            ]
            tp += len(pairs)
            fn += len(gl) - len(pairs)
            fp += len(pl) - len(pairs)
            for r, c_i in pairs:
                gtid, ptid = gl[r].track_id, pl[c_i].track_id
                cooccur[(gtid, ptid)] += 1
                prev = last_matched.get(gtid)
                if prev is not None and prev[0] != ptid:
                    if prev[1] == c:
                        within_idsw += 1
                    else:
                        cross_idsw += 1
                last_matched[gtid] = (ptid, c)

    g_list = sorted(gt_ids_s)
    p_list = sorted(pred_ids_s)
    cmat = np.zeros((len(g_list), len(p_list)), dtype=np.int64)
    gi_map = {v: i for i, v in enumerate(g_list)}
    pi_map = {v: j for j, v in enumerate(p_list)}
    for (g_id, p_id), cnt in cooccur.items():
        cmat[gi_map[g_id], pi_map[p_id]] = cnt
    ir, ic = linear_sum_assignment(-cmat)
    idtp = int(cmat[ir, ic].sum()) if cmat.size else 0
    idp = float(idtp) / float(max(1, total_pred))
    idr = float(idtp) / float(max(1, total_gt))
    idf1 = float(2 * idtp) / float(max(1, total_gt + total_pred))
    total_idsw = within_idsw + cross_idsw
    mota = 1.0 - float(fp + fn + total_idsw) / float(max(1, total_gt))

    # TrackEval HOTA on concatenated timeline
    hota = deta = assa = 0.0
    if total_gt > 0 and total_pred > 0:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            gt_f = bdir / "gt" / "mtmc_combined" / "gt" / "gt.txt"
            pr_f = bdir / "trackers" / "mtmc" / "mtmc_combined.txt"
            for out_p, fmap in ((gt_f, gt_frames), (pr_f, pred_frames)):
                out_p.parent.mkdir(parents=True, exist_ok=True)
                lines = []
                for c in sorted(offsets):
                    off = offsets[c]
                    for fid in sorted(fmap[c]):
                        gf = off + fid
                        for b in fmap[c][fid]:
                            x, y, w, h = b.xywh
                            lines.append(f"{gf},{b.track_id},{x:.4f},{y:.4f},{w:.4f},{h:.4f},1,1,1")
                out_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            te, mot_cls = import_trackeval()
            ds = mot_cls(
                {
                    "SKIP_SPLIT_FOL": True,
                    "GT_FOLDER": str(bdir / "gt"),
                    "TRACKERS_FOLDER": str(bdir / "trackers"),
                    "TRACKERS_TO_EVAL": ["mtmc"],
                    "TRACKER_SUB_FOLDER": "",
                    "SEQ_INFO": {"mtmc_combined": cursor},
                    "DO_PREPROC": True,
                    "CLASSES_TO_EVAL": ["pedestrian"],
                    "PRINT_CONFIG": False,
                }
            )
            ev = te.Evaluator(
                {
                    "USE_PARALLEL": False,
                    "PLOT_CURVES": False,
                    "PRINT_RESULTS": False,
                    "PRINT_CONFIG": False,
                    "TIME_PROGRESS": False,
                    "OUTPUT_SUMMARY": False,
                    "OUTPUT_DETAILED": False,
                    "LOG_ON_ERROR": None,
                }
            )
            res, _ = ev.evaluate([ds], [te.metrics.HOTA()])
            hb = res["MotChallenge2DBox"]["mtmc"]["mtmc_combined"]["pedestrian"]["HOTA"]
            hota = float(np.mean(hb["HOTA"]))
            deta = float(np.mean(hb["DetA"]))
            assa = float(np.mean(hb["AssA"]))

    return {
        "idf1": round(idf1, 4),
        "idp": round(idp, 4),
        "idr": round(idr, 4),
        "mota": round(mota, 4),
        "hota": round(hota, 4),
        "deta": round(deta, 4),
        "assa": round(assa, 4),
        "total_idsw": total_idsw,
        "within_cam_idsw": within_idsw,
        "cross_cam_idsw": cross_idsw,
    }


def _bench_model_latency(reid_trt: Path, reid_ov: Path, parity_json: Path) -> dict[str, Any]:
    parity = json.loads(parity_json.read_text(encoding="utf-8")) if parity_json.is_file() else {}
    rng = np.random.default_rng(7)
    crops_16 = [rng.integers(0, 256, (180, 140, 3), dtype=np.uint8) for _ in range(16)]

    emb_trt = NanoReIDEmbedder(reid_trt, backend="trt_fp16", hard_cap=3_000_000)
    emb_ov = NanoReIDEmbedder(reid_ov, backend="openvino_cpu", hard_cap=3_000_000)

    def _time(fn: Any, args: Any, iters: int = 30) -> tuple[float, float]:
        for _ in range(5):
            fn(args)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(args)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(ts)), 3), round(float(np.percentile(ts, 95)), 3)

    trt_b1_m, trt_b1_p95 = _time(emb_trt.predict_batch, crops_16[:1], iters=40)
    trt_b16_m, trt_b16_p95 = _time(emb_trt.predict_batch, crops_16, iters=30)
    ov_b1_m, ov_b1_p95 = _time(emb_ov.predict_batch, crops_16[:1], iters=25)
    ov_b8_m, ov_b8_p95 = _time(emb_ov.predict_batch, crops_16[:8], iters=20)

    return {
        "model_name": "OSNetAinDualPart (x0.5, 256x192)",
        "param_count": parity.get("param_count_onnx", emb_trt.param_count),
        "onnx_size_mb": parity.get("onnx_size_mb", 0.0),
        "engine_size_mb": parity.get("engine_size_mb", 0.0),
        "val_rank1": parity.get("val_rank1"),
        "val_pos_neg_cos_margin": parity.get("val_pos_neg_cos_margin"),
        "parity_gate_passed": parity.get("passed"),
        "parity_trt_fp16_min_cos": parity.get("parity_trt_fp16_vs_onnx_min_cos"),
        "parity_openvino_min_cos": parity.get("parity_openvino_vs_onnx_min_cos"),
        "trt_fp16_b1_mean_ms": trt_b1_m,
        "trt_fp16_b1_p95_ms": trt_b1_p95,
        "trt_fp16_b16_batch_mean_ms": trt_b16_m,
        "trt_fp16_b16_per_crop_ms": round(trt_b16_m / 16.0, 4),
        "trt_fp16_b16_p95_ms": trt_b16_p95,
        "openvino_cpu_b1_mean_ms": ov_b1_m,
        "openvino_cpu_b1_p95_ms": ov_b1_p95,
        "openvino_cpu_b8_batch_mean_ms": ov_b8_m,
        "openvino_cpu_b8_per_crop_ms": round(ov_b8_m / 8.0, 4),
        "openvino_cpu_b8_p95_ms": ov_b8_p95,
    }


def _bench_gallery_simd() -> dict[str, Any]:
    out: dict[str, Any] = {}
    rng = np.random.default_rng(123)
    for size in (1000, 10000):
        g_rs = StreamingVectorGallery(512, use_rust=True)
        g_py = StreamingVectorGallery(512, use_rust=False)
        embs = rng.normal(size=(size, 512)).astype(np.float32)
        embs /= np.maximum(1e-12, np.linalg.norm(embs, axis=1, keepdims=True))
        for i in range(size):
            cam = f"C{(i % 6) + 1}"
            pv = (1.0, 0.30 if i % 5 == 0 else 0.95)
            pl = f"59A{10000 + i}" if i % 4 == 0 else None
            g_rs.upsert(
                f"u{i}",
                f"G{i}",
                cam,
                "car",
                i * 10,
                i * 10 + 500,
                embs[i],
                part_vis=pv,
                plate_text=pl,
            )
            g_py.upsert(
                f"u{i}",
                f"G{i}",
                cam,
                "car",
                i * 10,
                i * 10 + 500,
                embs[i],
                part_vis=pv,
                plate_text=pl,
            )

        queries = embs[:100]
        t_rs: list[float] = []
        t_py: list[float] = []
        max_diff = 0.0
        for q in queries:
            t0 = time.perf_counter()
            hr = g_rs.search(
                q, exclude_cam="C1", allowed_classes=["car"], top_k=10, query_part_vis=(1.0, 0.35)
            )
            t_rs.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            hp = g_py.search(
                q, exclude_cam="C1", allowed_classes=["car"], top_k=10, query_part_vis=(1.0, 0.35)
            )
            t_py.append((time.perf_counter() - t1) * 1000.0)
            if hr and hp:
                max_diff = max(
                    max_diff, max(abs(a.sim - b.sim) for a, b in zip(hr, hp, strict=True))
                )

        rs_p95 = float(np.percentile(t_rs, 95))
        py_p95 = float(np.percentile(t_py, 95))
        out[f"n_{size}"] = {
            "rust_p50_ms": round(float(np.percentile(t_rs, 50)), 4),
            "rust_p95_ms": round(rs_p95, 4),
            "python_p50_ms": round(float(np.percentile(t_py, 50)), 4),
            "python_p95_ms": round(py_p95, 4),
            "speedup_p95": round(py_p95 / max(1e-6, rs_p95), 2),
            "max_abs_diff": float(max_diff),
        }
    return out


def _eval_synthehicle_scene(
    scene_dir: Path,
    *,
    detector: OnnxNanoDetector,
    reid: NanoReIDEmbedder,
    mtmc_cfg: MtmcConfig,
    frame_step: int = 1,
    max_frames: int = 1800,
) -> dict[str, Any]:
    topo = SpatioTemporalGraph.from_yaml(
        scene_dir / "topology.yaml", cfg=mtmc_cfg, image_wh=(1920, 1080)
    )
    cams = sorted(topo.cameras)
    gt_file = scene_dir / "gt_mtmc.txt"
    gt_per_cam: dict[str, list[_EvalBox]] = {c: [] for c in cams}
    for ln in gt_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = ln.split(",")
        cam, gid, fid = p[0], int(p[1]), int(p[2])
        if fid > max_frames or (fid - 1) % frame_step != 0:
            continue
        x, y, w, h = float(p[3]), float(p[4]), float(p[5]), float(p[6])
        if cam in gt_per_cam:
            gt_per_cam[cam].append(_EvalBox(frame_id=fid, track_id=gid, xywh=(x, y, w, h)))

    raw_per_cam: dict[str, list[tuple[int, int, str, tuple[float, float, float, float]]]] = {}
    observations: list[TrackletObservation] = []
    total_obs = 0
    selected_kf = 0

    for cam in cams:
        vpath = scene_dir / cam / "video.mp4"
        src = create_video_source(vpath, ingest_kind="opencv")
        fps = max(1.0, float(src.fps))
        tracker = PerspectiveCBIoUTracker(
            PerspectiveTrackerConfig(effective_fps=fps / float(frame_step), use_rust_core=True)
        )
        qgate = LazyQualityGate(ReidConfig())
        pooler = DualPrototypePooler(ReidConfig())
        proj = topo.projectors.get(cam)

        cam_boxes: list[tuple[int, int, str, tuple[float, float, float, float]]] = []
        trk_times: dict[int, tuple[int, int]] = {}
        trk_cls: dict[int, str] = {}
        trk_world_samples: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)

        with src:
            for fi, vf in enumerate(src):
                fid_1 = fi + 1
                if fid_1 > max_frames:
                    break
                if fi % frame_step != 0:
                    continue
                fr = vf.frame_bgr
                ts_ms = int(round(fi * 1000.0 / fps))
                dets = [d for d in detector.predict(fr) if d.class_id in {0, 1, 2, 3}]
                trks = tracker.update(
                    dets, frame_idx=fi, ts_ms=ts_ms, frame_wh=(src.width, src.height)
                )

                for tr in trks:
                    if tr.time_since_update > 0:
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
                    if tid not in trk_times:
                        trk_times[tid] = (ts_ms, ts_ms)
                    else:
                        trk_times[tid] = (trk_times[tid][0], ts_ms)
                    trk_cls[tid] = CANONICAL_CLASSES[int(tr.class_id)]
                    if proj is not None:
                        wpt = proj.project_point(0.5 * (x1 + x2), y2)
                        if wpt is not None:
                            trk_world_samples[tid].append((ts_ms, wpt))

                cands = qgate.select(fr, trks, frame_idx=fi, ts_ms=ts_ms)
                if cands:
                    crops = [
                        fr[
                            max(0, int(c.xyxy[1])) : min(fr.shape[0], int(c.xyxy[3])),
                            max(0, int(c.xyxy[0])) : min(fr.shape[1], int(c.xyxy[2])),
                        ]
                        for c in cands
                    ]
                    embs = reid.predict_batch(crops)
                    for c, crop, emb in zip(cands, crops, embs, strict=True):
                        attr = extract_lab_color_descriptor(crop)
                        pooler.add_observation(
                            c.track_id, emb, quality=c.quality, part_vis=c.part_vis, attr_hist=attr
                        )

        total_obs += qgate.total_track_observations
        selected_kf += qgate.selected_keyframes
        raw_per_cam[cam] = cam_boxes

        for tid, (t0, t1) in trk_times.items():
            try:
                proto = pooler.get_prototype(tid)
            except KeyError:
                continue
            wsamples = trk_world_samples.get(tid, [])
            observations.append(
                TrackletObservation(
                    uid=f"{cam}:{tid}",
                    camera_id=cam,
                    track_id=tid,
                    class_name=trk_cls[tid],
                    t_start_ms=t0,
                    t_end_ms=t1,
                    emb=proto.emb,
                    alt_emb=proto.alt_emb,
                    part_vis=proto.part_vis,
                    attr_hist=proto.attr_hist,
                    world_xy_m=wsamples[-1][1] if wsamples else None,
                    world_samples=tuple(wsamples),
                    quality=proto.mean_quality,
                )
            )

    observations.sort(key=lambda o: (o.t_end_ms, o.camera_id, o.track_id))

    # Online Associator (Rust SIMD)
    online_assoc = OnlineMtmcAssociator(topo, mtmc_cfg)
    online_uid_to_gid: dict[str, int] = {}
    assoc_lat_ms: list[float] = []
    t_on0 = time.perf_counter()
    for obs in observations:
        t_step0 = time.perf_counter()
        lk = online_assoc.associate(obs)
        assoc_lat_ms.append((time.perf_counter() - t_step0) * 1000.0)
        online_uid_to_gid[obs.uid] = int(lk.global_id.split("-")[1])
    online_wall_ms = (time.perf_counter() - t_on0) * 1000.0

    # Offline Associator (Masked k-Reciprocal HAC)
    offline_assoc = OfflineMtmcAssociator(topo, mtmc_cfg)
    t_off0 = time.perf_counter()
    off_links = offline_assoc.cluster(observations, dist_threshold=0.52)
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

    seq_lens = {c: max_frames for c in cams}
    res_on = _evaluate_mtmc(gt_per_cam, _map_pred(online_uid_to_gid), seq_lens)
    res_off = _evaluate_mtmc(gt_per_cam, _map_pred(offline_uid_to_gid), seq_lens)

    return {
        "num_cameras": len(cams),
        "num_tracklets": len(observations),
        "reid_forward_passes": selected_kf,
        "reid_skip_ratio": round(1.0 - float(selected_kf) / float(max(1, total_obs)), 4),
        "online_assoc_total_ms": round(online_wall_ms, 2),
        "online_assoc_p95_ms": round(float(np.percentile(assoc_lat_ms, 95)), 4)
        if assoc_lat_ms
        else 0.0,
        "offline_assoc_total_ms": round(offline_wall_ms, 2),
        "online": res_on,
        "offline": res_off,
    }


def _eval_vn_lpr_multimodal_fusion(
    *,
    detector: OnnxNanoDetector,
    reid: NanoReIDEmbedder,
    lpd: OnnxLpdPoseDetector,
    ocr: OnnxPlateOcr,
) -> dict[str, Any]:
    """Held-out VN tracklet cross-cam handover & Duplicate-Plate Clone Attack evaluation."""
    clips = (
        ("vid1908_img0578", Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4")),
        ("vid2107_113031", Path("data/prepared/vn_clips/vid2107_113031_test_01.mp4")),
    )
    pairs_a: list[TrackletObservation] = []
    pairs_b: list[TrackletObservation] = []
    true_same_pairs = 0
    ocr_fuzzy_injected = 0

    for cam_tag, clip_path in clips:
        if not clip_path.is_file():
            continue
        src = create_video_source(
            clip_path, ingest_kind="opencv", target_width=1280, target_height=720
        )
        tracker = PerspectiveCBIoUTracker(PerspectiveTrackerConfig(effective_fps=src.fps))
        lpr = LprCascade(lpd, ocr, cam_id=cam_tag)
        # Collect crops at early vs late track segments per confirmed/long track
        early_buf: dict[int, list[tuple[np.ndarray, float, tuple[float, float]]]] = defaultdict(
            list
        )
        late_buf: dict[int, list[tuple[np.ndarray, float, tuple[float, float]]]] = defaultdict(list)
        cls_map: dict[int, str] = {}
        plate_map: dict[int, TrackPlateState] = {}

        with src:
            for fi, vf in enumerate(src):
                if fi >= 300:
                    break
                fr = vf.frame_bgr
                fh, fw = fr.shape[:2]
                dets = detector.predict(fr)
                trks = tracker.update(dets, frame_idx=fi, ts_ms=vf.ts_ms, frame_wh=(fw, fh))
                pstates = lpr.process_frame(fr, trks, frame_idx=fi)
                for tid, st in pstates.items():
                    if st.status == "CONFIRMED" and st.plate_text:
                        plate_map[int(tid)] = st
                for tr in trks:
                    if tr.time_since_update > 0 or tr.class_id not in {0, 1, 2, 3}:
                        continue
                    x1, y1, x2, y2 = tr.xyxy
                    if (x2 - x1) * (y2 - y1) < 900.0:
                        continue
                    crop = fr[
                        max(0, int(y1)) : min(fh, int(y2)), max(0, int(x1)) : min(fw, int(x2))
                    ]
                    if crop.size == 0:
                        continue
                    tid = int(tr.track_id)
                    cls_map[tid] = CANONICAL_CLASSES[int(tr.class_id)]
                    target_buf = early_buf[tid] if len(early_buf[tid]) < 4 else late_buf[tid]
                    if len(target_buf) < 4 and (fi % 4 == 0):
                        target_buf.append((crop.copy(), float(tr.conf), (1.0, 0.85)))

        # Build simulated downstream camera pairs on tracks with confirmed plate or >=2 crops.
        conf_sub = {"0": "O", "8": "B", "1": "I", "5": "S"}
        for tid in sorted(cls_map):
            eb = early_buf.get(tid, [])
            lb = late_buf.get(tid, [])
            if len(eb) < 2 or len(lb) < 2:
                continue
            embs_e = reid.predict_batch([x[0] for x in eb])
            embs_l = reid.predict_batch([x[0] for x in lb])
            vec_e = np.mean(embs_e, axis=0)
            vec_e = (vec_e / max(1e-12, float(np.linalg.norm(vec_e)))).astype(np.float32)
            # Simulate harsh downstream angle/rain contrast shift on B crop
            b_crop = cv2.convertScaleAbs(lb[-1][0], alpha=0.72, beta=-18)
            vec_l = reid.predict(b_crop)
            vec_l = (0.75 * vec_l + 0.25 * np.mean(embs_l, axis=0)).astype(np.float32)
            vec_l = (vec_l / max(1e-12, float(np.linalg.norm(vec_l)))).astype(np.float32)

            ps = plate_map.get(tid)
            ps_b = ps
            if ps is not None and ps.plate_text and (tid % 2 == 1):
                # Corrupt 1 confusion character to exercise Tier 1.5 Fuzzy OCR
                chars = list(ps.plate_text)
                for idx_c, ch in enumerate(chars):
                    if ch in conf_sub:
                        chars[idx_c] = conf_sub[ch]
                        ocr_fuzzy_injected += 1
                        break
                ps_b = ps.model_copy(update={"plate_text": "".join(chars)})

            gid_idx = true_same_pairs
            true_same_pairs += 1
            pairs_a.append(
                TrackletObservation(
                    uid=f"VN_CAM_A:{cam_tag}:{tid}",
                    camera_id="VN_CAM_A",
                    track_id=1000 + gid_idx,
                    class_name=cls_map[tid],
                    t_start_ms=gid_idx * 15000,
                    t_end_ms=gid_idx * 15000 + 2000,
                    emb=vec_e,
                    attr_hist=extract_lab_color_descriptor(eb[0][0]),
                    quality=0.85,
                    plate_state=ps,
                )
            )
            pairs_b.append(
                TrackletObservation(
                    uid=f"VN_CAM_B:{cam_tag}:{tid}",
                    camera_id="VN_CAM_B",
                    track_id=2000 + gid_idx,
                    class_name=cls_map[tid],
                    t_start_ms=gid_idx * 15000 + 9000,
                    t_end_ms=gid_idx * 15000 + 11000,
                    emb=vec_l,
                    attr_hist=extract_lab_color_descriptor(b_crop),
                    quality=0.80,
                    plate_state=ps_b,
                )
            )

    topo = SpatioTemporalGraph(
        cameras={"VN_CAM_A", "VN_CAM_B"},
        overlap_pairs=set(),
        transitions={
            ("VN_CAM_A", "VN_CAM_B"): TransitionEdge(
                "VN_CAM_A", "VN_CAM_B", t_min_ms=3000, t_max_ms=25000, mu_ms=7000, sigma_ms=4000
            )
        },
        cfg=MtmcConfig(),
    )

    # 1. Visual-Only (strip plates)
    vis_assoc = OnlineMtmcAssociator(topo, MtmcConfig())
    vis_hits = 0
    for oa, ob in zip(pairs_a, pairs_b, strict=True):
        oa_np = TrackletObservation(
            uid=oa.uid,
            camera_id=oa.camera_id,
            track_id=oa.track_id,
            class_name=oa.class_name,
            t_start_ms=oa.t_start_ms,
            t_end_ms=oa.t_end_ms,
            emb=oa.emb,
            attr_hist=oa.attr_hist,
            quality=oa.quality,
        )
        ob_np = TrackletObservation(
            uid=ob.uid,
            camera_id=ob.camera_id,
            track_id=ob.track_id,
            class_name=ob.class_name,
            t_start_ms=ob.t_start_ms,
            t_end_ms=ob.t_end_ms,
            emb=ob.emb,
            attr_hist=ob.attr_hist,
            quality=ob.quality,
        )
        link_a = vis_assoc.associate(oa_np)
        link_b = vis_assoc.associate(ob_np)
        if link_a.global_id == link_b.global_id:
            vis_hits += 1

    # 2. LPR-Fused Multi-Modal + Duplicate-Plate Clone Attack Injection
    mm_assoc = OnlineMtmcAssociator(topo, MtmcConfig())
    mm_hits = 0
    tier_counts: dict[str, int] = defaultdict(int)
    for oa, ob in zip(pairs_a, pairs_b, strict=True):
        link_a = mm_assoc.associate(oa)
        link_b = mm_assoc.associate(ob)
        tier_counts[link_b.match_tier] += 1
        if link_a.global_id == link_b.global_id:
            mm_hits += 1

    # Clone-plate attacks: distinct vehicles sharing confirmed plate with impossible dt (< t_min_ms)
    confirmed_a = [oa for oa in pairs_a if oa.plate_state is not None and oa.plate_state.plate_text]
    clone_injected = 0
    clone_false_merges = 0
    for idx_c, oa in enumerate(confirmed_a[:5]):
        clone_injected += 1
        fake_vec = -oa.emb  # opposite appearance
        clone_obs = TrackletObservation(
            uid=f"VN_CAM_B:CLONE:{idx_c}",
            camera_id="VN_CAM_B",
            track_id=9000 + idx_c,
            class_name=oa.class_name,
            t_start_ms=oa.t_end_ms + 50,  # dt = 50ms < t_min_ms = 3000ms
            t_end_ms=oa.t_end_ms + 1500,
            emb=fake_vec,
            quality=0.85,
            plate_state=TrackPlateState(
                track_id=9000 + idx_c,
                status="CONFIRMED",
                plate_text=oa.plate_state.plate_text if oa.plate_state else "59A99999",
                conf=0.96,
                valid_votes=4,
                consensus_ratio=1.0,
                locked=True,
            ),
        )
        l_clone = mm_assoc.associate(clone_obs)
        if l_clone.match_tier != "NEW":
            clone_false_merges += 1

    vis_recall = vis_hits / float(max(1, true_same_pairs))
    mm_recall = mm_hits / float(max(1, true_same_pairs))
    return {
        "total_vn_handover_pairs": true_same_pairs,
        "confirmed_plate_pairs": len(confirmed_a),
        "ocr_fuzzy_1char_injected": ocr_fuzzy_injected,
        "visual_only_recall": round(vis_recall, 4),
        "multimodal_lpr_recall": round(mm_recall, 4),
        "lpr_recall_lift_pt": round((mm_recall - vis_recall) * 100.0, 2),
        "match_tier_breakdown": dict(tier_counts),
        "clone_attacks_injected": clone_injected,
        "clone_false_merges": clone_false_merges,
        "anomalies_flagged": len(mm_assoc.anomalies),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark M9 All-Nano Re-ID & MTMC.")
    parser.add_argument(
        "--veh-engine", type=Path, default=Path("models/trt/yolo11n_vn_v2.fp16.engine")
    )
    parser.add_argument(
        "--reid-trt", type=Path, default=Path("models/trt/osnet_ain_x0_5_vn.fp16.engine")
    )
    parser.add_argument(
        "--reid-ov", type=Path, default=Path("models/openvino/osnet_ain_x0_5_vn.xml")
    )
    parser.add_argument(
        "--lpd-engine", type=Path, default=Path("models/trt/lpd_pose_4corner.fp16.engine")
    )
    parser.add_argument(
        "--ocr-engine", type=Path, default=Path("models/trt/lpr_ocr_nano.fp16.engine")
    )
    parser.add_argument(
        "--synthehicle-dir",
        type=Path,
        default=Path("../edge-mtmc-tracker/data/prepared/synthehicle"),
    )
    parser.add_argument("--synthehicle-step", type=int, default=3)
    parser.add_argument(
        "--out-json", type=Path, default=Path("eval/results/M9_reid_mtmc_benchmark.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    model_bench = _bench_model_latency(
        args.reid_trt, args.reid_ov, Path("eval/results/M9_reid_train_and_parity.json")
    )
    gallery_bench = _bench_gallery_simd()

    det = OnnxNanoDetector(
        runner=create_tensor_runner(args.veh_engine, "trt_fp16", hard_cap=3_000_000),
        model_name=args.veh_engine.stem,
        class_mode="canonical",
        conf_floor=0.22,
        iou_thres=0.55,
        suppress_riders=True,
    )
    det.warmup(2)
    reid = NanoReIDEmbedder(args.reid_trt, backend="trt_fp16", hard_cap=3_000_000)
    reid.warmup(8)

    mtmc_cfg = MtmcConfig(use_rust_gallery=True)
    synth_scenes: dict[str, Any] = {}
    for sc in ("Town01-N-day", "Town01-O-day"):
        sc_dir = args.synthehicle_dir / sc
        if sc_dir.is_dir():
            synth_scenes[sc] = _eval_synthehicle_scene(
                sc_dir, detector=det, reid=reid, mtmc_cfg=mtmc_cfg, frame_step=args.synthehicle_step
            )

    synth_overall: dict[str, Any] = {}
    if synth_scenes:
        tot_trks = max(1, sum(int(s["num_tracklets"]) for s in synth_scenes.values()))
        for mode in ("online", "offline"):
            synth_overall[mode] = {
                "idf1": round(
                    sum(
                        float(s[mode]["idf1"]) * int(s["num_tracklets"])
                        for s in synth_scenes.values()
                    )
                    / tot_trks,
                    4,
                ),
                "mota": round(
                    sum(
                        float(s[mode]["mota"]) * int(s["num_tracklets"])
                        for s in synth_scenes.values()
                    )
                    / tot_trks,
                    4,
                ),
                "hota": round(
                    sum(
                        float(s[mode]["hota"]) * int(s["num_tracklets"])
                        for s in synth_scenes.values()
                    )
                    / tot_trks,
                    4,
                ),
                "total_idsw": sum(int(s[mode]["total_idsw"]) for s in synth_scenes.values()),
            }
        synth_overall["reid_forward_passes"] = sum(
            int(s["reid_forward_passes"]) for s in synth_scenes.values()
        )
        synth_overall["reid_skip_ratio"] = round(
            sum(
                float(s["reid_skip_ratio"]) * int(s["num_tracklets"]) for s in synth_scenes.values()
            )
            / tot_trks,
            4,
        )

    lpd = OnnxLpdPoseDetector(
        runner=create_tensor_runner(args.lpd_engine, "trt_fp16", hard_cap=3_000_000),
        model_name=args.lpd_engine.stem,
    )
    ocr = OnnxPlateOcr(runner=create_tensor_runner(args.ocr_engine, "trt_fp16", hard_cap=2_000_000))
    lpd.warmup(1)
    ocr.warmup(1)
    vn_eval = _eval_vn_lpr_multimodal_fusion(detector=det, reid=reid, lpd=lpd, ocr=ocr)

    payload = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "model_and_runtime": model_bench,
        "rust_simd_gallery_bench": gallery_bench,
        "synthehicle_mtmc": {
            "frame_step": args.synthehicle_step,
            "overall": synth_overall,
            "scenes": synth_scenes,
        },
        "vn_multimodal_lpr_fusion": vn_eval,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
