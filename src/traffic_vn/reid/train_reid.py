"""Zero-leakage offline training & export for All-Nano OSNet-AIN x0.5 Dual-Part Re-ID."""

from __future__ import annotations

import contextlib
import json
import random
import re
import subprocess
import time
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import onnx

from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.reid.embedder import (
    NanoReIDEmbedder,
    detect_embedding_collapse,
    prepare_reid_batch_nchw,
)
from traffic_vn.runtime.backends import create_tensor_runner
from traffic_vn.runtime.ingest import create_video_source
from traffic_vn.schemas import PerspectiveTrackerConfig
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker

if TYPE_CHECKING:
    import onnxslim
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from traffic_vn.reid.osnet_model import OSNetAinDualPart
else:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:  # pragma: no cover - CPU-only env without torch extra
        torch = None
        nn = None
        F = None
    try:
        import onnxslim
    except ImportError:  # pragma: no cover - CPU-only env without gpu extra
        onnxslim = None

_TRAIN_CLIPS: tuple[Path, ...] = (
    Path("data/prepared/vn_clips/vid1908_100801_train_01.mp4"),
    Path("data/prepared/vn_clips/vid1908_100801_train_02.mp4"),
    Path("data/prepared/vn_clips/vid2107_101121_train_01.mp4"),
    Path("data/prepared/vn_clips/vid2107_101121_train_02.mp4"),
)
_VAL_CLIPS: tuple[Path, ...] = (
    Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
    Path("data/prepared/vn_clips/vid2107_105650_val_01.mp4"),
)
_TRAIN_SESSION_IDS: frozenset[str] = frozenset({"vid1908_100801", "vid2107_101121"})
_VAL_SESSION_IDS: frozenset[str] = frozenset({"vid1908_img0578", "vid2107_105650"})
_TEST_SESSION_IDS: frozenset[str] = frozenset({"vid1908_img0577", "vid2107_113031"})
_SESSION_SUFFIX_RE = re.compile(r"_(?:train|val|test)_\d+$")

_TRAIN_DET_DATASET = Path("data/prepared/vn_vehicle_v2")
_TEACHER_ONNX = Path("../edge-mtmc-tracker/models/resnet34_veri776.onnx")
_CACHE_DIR = Path("runs/reid_train_cache")
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _require_torch() -> Any:
    if torch is None:
        raise AppError(
            ErrorCode.CV_MODEL_001,
            "PyTorch is required for Re-ID training/evaluation (install gpu extra)",
        )
    return torch


def extract_session_id(clip_or_track_key: str | Path) -> str:
    """Extract canonical session/camera identifier from a clip path, stem, or tracklet key."""
    if isinstance(clip_or_track_key, Path):
        stem = clip_or_track_key.stem
    else:
        head = clip_or_track_key.split("|", 1)[0].split(":", 1)[0]
        stem = Path(head).stem
    return _SESSION_SUFFIX_RE.sub("", stem)


def extract_clip_and_identity(track_key: str) -> tuple[str, str]:
    """Parse `(clip_or_cam, identity_id)` from `cam|identity` or `clip:tid:cls` tracklet keys."""
    if "|" in track_key:
        cam, ident = track_key.split("|", 1)
        return cam, ident
    clip = track_key.split(":", 1)[0]
    return clip, track_key


def split_tracklets_cross_session(
    train_track_map: dict[str, list[np.ndarray]],
    val_track_map: dict[str, list[np.ndarray]] | None = None,
    *,
    val_sessions: Collection[str] = _VAL_SESSION_IDS,
    test_sessions: Collection[str] = _TEST_SESSION_IDS,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    """Enforce strict session/camera disjointness across train, val, and held-out test splits."""
    val_sess_set = frozenset(val_sessions)
    test_sess_set = frozenset(test_sessions)

    if val_track_map is not None:
        train_out = {
            k: v
            for k, v in train_track_map.items()
            if extract_session_id(k) not in val_sess_set
            and extract_session_id(k) not in test_sess_set
        }
        val_out = {
            k: v for k, v in val_track_map.items() if extract_session_id(k) not in test_sess_set
        }
    else:
        train_out = {}
        val_out = {}
        for k, v in train_track_map.items():
            sess = extract_session_id(k)
            if sess in test_sess_set:
                continue
            if sess in val_sess_set:
                val_out[k] = v
            else:
                train_out[k] = v

    train_sessions = {extract_session_id(k) for k in train_out}
    val_sessions_used = {extract_session_id(k) for k in val_out}
    if not train_sessions.isdisjoint(val_sessions_used):
        overlap = sorted(train_sessions & val_sessions_used)
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Cross-session Re-ID split violation: train/val overlap {overlap}",
        )
    if not train_sessions.isdisjoint(test_sess_set) or not val_sessions_used.isdisjoint(
        test_sess_set
    ):
        raise AppError(ErrorCode.CV_DATA_001, "Test session leaked into Re-ID train/val split")
    if not train_out or not val_out:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Empty cross-session Re-ID split (train={len(train_out)}, val={len(val_out)})",
        )
    return train_out, val_out


def is_excluded_rkd_image(
    img_path: Path,
    excluded_sessions: Collection[str] = _VAL_SESSION_IDS | _TEST_SESSION_IDS,
) -> bool:
    """Return True if an image path belongs to any held-out val/test session or split."""
    if img_path.parent.name.lower() in {"val", "test"}:
        return True
    stem_low = img_path.stem.lower()
    if "_val_" in stem_low or "_test_" in stem_low:
        return True
    return any(sess.lower() in stem_low for sess in excluded_sessions if sess)


def _prepare_teacher_batch_nchw(
    crops_bgr: Sequence[np.ndarray] | np.ndarray,
    *,
    size_wh: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Convert BGR crops to RGB ImageNet-normalized NCHW float32 tensor for ResNet34 teacher."""
    n = len(crops_bgr)
    w_t, h_t = int(size_wh[0]), int(size_wh[1])
    if n == 0:
        return np.empty((0, 3, h_t, w_t), dtype=np.float32)
    batch_rgb = np.empty((n, 3, h_t, w_t), dtype=np.float32)
    for j, im in enumerate(crops_bgr):
        res_bgr = cv2.resize(im, (w_t, h_t), interpolation=cv2.INTER_LINEAR)
        res_rgb = res_bgr[:, :, ::-1]
        batch_rgb[j] = res_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray((batch_rgb - _IMAGENET_MEAN) / _IMAGENET_STD, dtype=np.float32)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _extract_vn_tracklets(
    vehicle_engine: Path,
    *,
    clips: Sequence[Path],
    cache_path: Path,
    frame_step: int = 2,
    max_crops_per_track: int = 10,
) -> dict[str, list[np.ndarray]]:
    """Collect pose-diverse tracklet crops strictly from the specified VN clips."""
    if cache_path.is_file():
        loaded = np.load(cache_path, allow_pickle=False)
        keys = loaded["keys"].tolist()
        counts = loaded["counts"].tolist()
        imgs = loaded["imgs"]
        out: dict[str, list[np.ndarray]] = {}
        cursor = 0
        for k, cnt in zip(keys, counts, strict=True):
            out[str(k)] = [imgs[cursor + j].copy() for j in range(int(cnt))]
            cursor += int(cnt)
        if out:
            return out

    runner = create_tensor_runner(vehicle_engine, "trt_fp16", hard_cap=3_000_000)
    det = OnnxNanoDetector(
        runner=runner,
        model_name=vehicle_engine.stem,
        class_mode="canonical",
        conf_floor=0.25,
        iou_thres=0.55,
        suppress_riders=True,
    )
    det.warmup(2)

    raw_tracks: dict[str, list[tuple[int, np.ndarray]]] = {}
    for clip in clips:
        if not clip.is_file():
            continue
        src = create_video_source(clip, ingest_kind="opencv", target_width=1280, target_height=720)
        tracker = PerspectiveCBIoUTracker(
            PerspectiveTrackerConfig(effective_fps=max(5.0, src.fps / float(frame_step)))
        )
        with src:
            for fi, vf in enumerate(src):
                if fi % frame_step != 0:
                    continue
                fr = vf.frame_bgr
                fh, fw = fr.shape[:2]
                dets = det.predict(fr)
                trks = tracker.update(dets, frame_idx=fi, ts_ms=vf.ts_ms, frame_wh=(fw, fh))
                for tr in trks:
                    if tr.time_since_update > 0:
                        continue
                    x1, y1, x2, y2 = tr.xyxy
                    bw, bh = x2 - x1, y2 - y1
                    if bw * bh < 750.0 or min(bw, bh) < 18.0:
                        continue
                    # Skip heavy border truncation
                    if x1 < 4.0 or y1 < 4.0 or x2 > fw - 4.0 or y2 > fh - 4.0:
                        continue
                    key = f"{clip.stem}:{tr.track_id}:{tr.class_id}"
                    buf = raw_tracks.setdefault(key, [])
                    if buf and (fi - buf[-1][0]) < 4:
                        continue
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(fw, int(x2)), min(fh, int(y2))
                    crop = cv2.resize(
                        fr[iy1:iy2, ix1:ix2], (192, 256), interpolation=cv2.INTER_AREA
                    )
                    buf.append((fi, crop))

    selected: dict[str, list[np.ndarray]] = {}
    for key, items in raw_tracks.items():
        if len(items) < 4:
            continue
        if len(items) > max_crops_per_track:
            idxs = np.linspace(0, len(items) - 1, max_crops_per_track, dtype=int)
            selected[key] = [items[i][1] for i in idxs]
        else:
            selected[key] = [it[1] for it in items]

    all_keys = sorted(selected)
    counts_arr = np.asarray([len(selected[k]) for k in all_keys], dtype=np.int32)
    flat_imgs = np.stack([im for k in all_keys for im in selected[k]], axis=0).astype(np.uint8)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, keys=np.asarray(all_keys), counts=counts_arr, imgs=flat_imgs)
    return selected


def _extract_vn_train_tracklets(
    vehicle_engine: Path,
    *,
    cache_path: Path,
    frame_step: int = 2,
    max_crops_per_track: int = 10,
) -> dict[str, list[np.ndarray]]:
    """Collect pose-diverse tracklet crops strictly from the 4 VN train clips."""
    return _extract_vn_tracklets(
        vehicle_engine,
        clips=_TRAIN_CLIPS,
        cache_path=cache_path,
        frame_step=frame_step,
        max_crops_per_track=max_crops_per_track,
    )


def _extract_rkd_teacher_cache(
    *,
    cache_path: Path,
    dataset_dir: Path = _TRAIN_DET_DATASET,
    teacher_onnx: Path = _TEACHER_ONNX,
    use_kd: bool = True,
    excluded_sessions: Collection[str] = _VAL_SESSION_IDS | _TEST_SESSION_IDS,
    max_samples: int = 6000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample train-only crops (excluding val/test sessions) and precompute RGB ResNet34 KD."""
    if not use_kd:
        return np.empty((0, 256, 192, 3), dtype=np.uint8), np.empty((0, 512), dtype=np.float32)

    if not teacher_onnx.is_file():
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Teacher Re-ID ONNX model not found for use_kd=True: {teacher_onnx}",
        )

    if cache_path.is_file():
        loaded = np.load(cache_path, allow_pickle=False)
        rgb_ok = "rgb_norm" in loaded and int(loaded["rgb_norm"]) == 1
        if rgb_ok and "crops" in loaded and "teacher_embs" in loaded:
            embs = loaded["teacher_embs"]
            if len(embs) > 0 and bool(np.any(embs != 0.0)):
                return loaded["crops"], embs

    img_dir = dataset_dir / "images" / "train"
    lbl_dir = dataset_dir / "labels" / "train"
    img_paths = [
        p
        for p in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        if not is_excluded_rkd_image(p, excluded_sessions)
    ]
    rng = random.Random(seed)
    rng.shuffle(img_paths)

    crops: list[np.ndarray] = []
    for ip in img_paths:
        if len(crops) >= max_samples:
            break
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            continue
        img = cv2.imread(str(ip))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(lines)
        taken = 0
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id not in {0, 1, 2, 3, 4}:
                continue
            xc, yc, bw_n, bh_n = map(float, parts[1:5])
            bw, bh = bw_n * iw, bh_n * ih
            if bw * bh < 900.0 or min(bw, bh) < 22.0:
                continue
            x1 = max(0, int((xc - 0.5 * bw_n) * iw))
            y1 = max(0, int((yc - 0.5 * bh_n) * ih))
            x2 = min(iw, int((xc + 0.5 * bw_n) * iw))
            y2 = min(ih, int((yc + 0.5 * bh_n) * ih))
            if x2 <= x1 + 10 or y2 <= y1 + 10:
                continue
            crops.append(cv2.resize(img[y1:y2, x1:x2], (192, 256), interpolation=cv2.INTER_AREA))
            taken += 1
            if taken >= 3 or len(crops) >= max_samples:
                break

    if not crops:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"No eligible train crops extracted for RKD teacher cache from {img_dir}",
        )

    crops_arr = np.stack(crops, axis=0).astype(np.uint8)
    teacher_embs = np.empty((len(crops_arr), 512), dtype=np.float32)

    import onnxruntime as ort

    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        with contextlib.suppress(Exception):
            preload()
    sess = ort.InferenceSession(
        str(teacher_onnx),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    in_name = sess.get_inputs()[0].name
    for i in range(0, len(crops_arr), 64):
        chunk = crops_arr[i : i + 64]
        normed = _prepare_teacher_batch_nchw(chunk, size_wh=(256, 256))
        out = sess.run(None, {in_name: normed})[0]
        norms = np.maximum(1e-12, np.linalg.norm(out, axis=1, keepdims=True))
        teacher_embs[i : i + len(chunk)] = (out / norms).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        crops=crops_arr,
        teacher_embs=teacher_embs,
        rgb_norm=np.array(1, dtype=np.int32),
    )
    return crops_arr, teacher_embs


def _batch_hard_soft_triplet(emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Soft-margin Batch-Hard Triplet Loss over cosine distances `[0, 2]`."""
    sim = emb @ emb.t()
    dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    n = emb.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos_mask = same & (~eye)
    neg_mask = ~same

    dist_pos = dist.masked_fill(~pos_mask, -1.0)
    hardest_pos = dist_pos.max(dim=1).values
    dist_neg = dist.masked_fill(~neg_mask, 1e4)
    hardest_neg = dist_neg.min(dim=1).values

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not bool(valid.any()):
        return emb.sum() * 0.0
    loss = F.softplus(3.0 * (hardest_pos[valid] - hardest_neg[valid])).mean()
    return loss


def _augment_gpu_batch(
    x_bchw: torch.Tensor,
    *,
    erase_p: float = 0.45,
    py_rng: random.Random | None = None,
    torch_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Fast sync-free GPU augmentations matching day/night/rain/occlusion VN edge distortions."""
    th = _require_torch()
    b, _, h, w = x_bchw.shape
    flip_mask = th.rand((b, 1, 1, 1), device=x_bchw.device, generator=torch_gen) < 0.5
    x_bchw = th.where(flip_mask, th.flip(x_bchw, dims=[3]), x_bchw)
    gain = 1.0 + (th.rand((b, 1, 1, 1), device=x_bchw.device, generator=torch_gen) - 0.5) * 0.45
    bias = (th.rand((b, 3, 1, 1), device=x_bchw.device, generator=torch_gen) - 0.5) * 0.25
    x_bchw = x_bchw * gain + bias
    # Seeded CPU-side RNG avoids GPU synchronization while keeping occlusion deterministic.
    rng_local = py_rng if py_rng is not None else random
    if erase_p > 0.0:
        for i in range(b):
            if rng_local.random() < erase_p:
                eh = int(h * rng_local.uniform(0.10, 0.35))
                ew = int(w * rng_local.uniform(0.15, 0.45))
                ey = rng_local.randint(0, max(0, h - eh))
                ex = rng_local.randint(0, max(0, w - ew))
                x_bchw[i, :, ey : ey + eh, ex : ex + ew] = 0.0
    return x_bchw


def _eval_reid_rank1_margin(
    model: OSNetAinDualPart,
    val_tracks: dict[str, list[np.ndarray]],
    device: torch.device,
    *,
    gallery_tracks: dict[str, list[np.ndarray]] | None = None,
) -> tuple[float, float, bool]:
    """Evaluate cross-clip / cross-camera gallery vs query Rank-1 and pos-neg cosine margin."""
    th = _require_torch()
    model.eval()
    query_embs: list[np.ndarray] = []
    query_ids: list[str] = []
    query_clips: list[str] = []
    gal_embs: list[np.ndarray] = []
    gal_ids: list[str] = []
    gal_clips: list[str] = []

    with th.no_grad():
        if gallery_tracks is not None:
            for key, crops in sorted(val_tracks.items()):
                clip, ident = extract_clip_and_identity(key)
                q_batch = th.from_numpy(prepare_reid_batch_nchw(crops)).to(device)
                q_vec = F.normalize(model(q_batch).mean(dim=0, keepdim=True), p=2, dim=1)
                query_embs.append(q_vec[0].cpu().numpy())
                query_ids.append(ident)
                query_clips.append(clip)
            for key, crops in sorted(gallery_tracks.items()):
                clip, ident = extract_clip_and_identity(key)
                g_batch = th.from_numpy(prepare_reid_batch_nchw(crops)).to(device)
                g_vec = F.normalize(model(g_batch).mean(dim=0, keepdim=True), p=2, dim=1)
                gal_embs.append(g_vec[0].cpu().numpy())
                gal_ids.append(ident)
                gal_clips.append(clip)
        else:
            parsed = [
                (key, *extract_clip_and_identity(key), crops)
                for key, crops in sorted(val_tracks.items())
            ]
            clips_by_id: dict[str, set[str]] = {}
            for _, clip, ident, _ in parsed:
                clips_by_id.setdefault(ident, set()).add(clip)
            has_cross_clip_ids = any(len(cs) >= 2 for cs in clips_by_id.values())

            if has_cross_clip_ids:
                # Cross-camera / cross-clip retrieval: exclude same-clip same-identity matches.
                for _, clip, ident, crops in parsed:
                    batch = th.from_numpy(prepare_reid_batch_nchw(crops)).to(device)
                    vec = (
                        F.normalize(model(batch).mean(dim=0, keepdim=True), p=2, dim=1)[0]
                        .cpu()
                        .numpy()
                    )
                    gal_embs.append(vec)
                    gal_ids.append(ident)
                    gal_clips.append(clip)
                    if len(clips_by_id[ident]) >= 2:
                        query_embs.append(vec)
                        query_ids.append(ident)
                        query_clips.append(clip)
            else:
                # Held-out multi-session val clips without shared GT IDs: pool all clips as gallery.
                for key, clip, _ident, crops in parsed:
                    mid = max(1, len(crops) // 2)
                    q_batch = th.from_numpy(prepare_reid_batch_nchw(crops[:mid])).to(device)
                    g_batch = th.from_numpy(prepare_reid_batch_nchw(crops[mid:])).to(device)
                    q_vec = F.normalize(model(q_batch).mean(dim=0, keepdim=True), p=2, dim=1)
                    g_vec = F.normalize(model(g_batch).mean(dim=0, keepdim=True), p=2, dim=1)
                    query_embs.append(q_vec[0].cpu().numpy())
                    gal_embs.append(g_vec[0].cpu().numpy())
                    query_ids.append(key)
                    gal_ids.append(key)
                    query_clips.append(f"{clip}#q")
                    gal_clips.append(f"{clip}#g")

    if not query_embs or not gal_embs:
        raise AppError(ErrorCode.CV_DATA_001, "Empty query or gallery embeddings in Re-ID eval")

    q_mat = np.stack(query_embs, axis=0)
    g_mat = np.stack(gal_embs, axis=0)
    sim = q_mat @ g_mat.T

    q_id_arr = np.asarray(query_ids)
    g_id_arr = np.asarray(gal_ids)
    q_clip_arr = np.asarray(query_clips)
    g_clip_arr = np.asarray(gal_clips)

    same_id = q_id_arr[:, None] == g_id_arr[None, :]
    same_clip = q_clip_arr[:, None] == g_clip_arr[None, :]
    valid_mask = ~(same_id & same_clip)
    pos_mask = same_id & valid_mask
    neg_mask = (~same_id) & valid_mask

    masked_sim = np.where(valid_mask, sim, -np.inf)
    top1_hits = 0
    valid_queries = 0
    for i in range(len(query_ids)):
        if not np.any(pos_mask[i]):
            continue
        valid_queries += 1
        best_j = int(np.argmax(masked_sim[i]))
        if gal_ids[best_j] == query_ids[i]:
            top1_hits += 1

    rank1 = top1_hits / float(max(1, valid_queries))
    pos_vals = sim[pos_mask]
    neg_vals = sim[neg_mask]
    margin = (
        float(np.mean(pos_vals) - np.mean(neg_vals))
        if pos_vals.size > 0 and neg_vals.size > 0
        else 0.0
    )
    collapsed = detect_embedding_collapse(np.vstack([q_mat, g_mat]))
    return round(rank1, 4), round(margin, 4), collapsed


def load_veri776_train_tracks(
    veri_train_dir: Path,
    *,
    max_crops_per_id: int = 32,
    min_crops_per_id: int = 2,
    verify_test_dirs: Sequence[Path] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Load VeRi-776 train images stratified across cameras with strict test-ID exclusion."""
    if not veri_train_dir.is_dir():
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"VeRi-776 train directory not found: {veri_train_dir}",
        )

    def _parse_vid_cam(path: Path) -> tuple[int, str]:
        parts = path.stem.split("_")
        if len(parts) < 3 or not parts[1].startswith("c") or not parts[1][1:].isdigit():
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Invalid VeRi-776 filename format: {path.name}",
            )
        return int(parts[0]), parts[1]

    if verify_test_dirs is None:
        verify_test_dirs = (
            veri_train_dir.parent / "image_query",
            veri_train_dir.parent / "image_test",
        )
    excluded_vids: set[int] = set()
    for test_dir in verify_test_dirs:
        if test_dir.is_dir():
            for p in test_dir.iterdir():
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    vid, _cam = _parse_vid_cam(p)
                    excluded_vids.add(vid)

    by_vid_cam: dict[int, dict[str, list[Path]]] = {}
    for p in sorted(veri_train_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            continue
        vid, cam = _parse_vid_cam(p)
        if vid in excluded_vids:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"VeRi-776 leakage detected: vehicle {vid} present in both train and query/test",
            )
        by_vid_cam.setdefault(vid, {}).setdefault(cam, []).append(p)

    tracks: dict[str, list[np.ndarray]] = {}
    for vid in sorted(by_vid_cam):
        cam_map = by_vid_cam[vid]
        cams = sorted(cam_map)
        picked: list[Path] = []
        cursor = 0
        while len(picked) < max_crops_per_id:
            progressed = False
            for c in cams:
                paths = cam_map[c]
                if cursor < len(paths):
                    picked.append(paths[cursor])
                    progressed = True
                    if len(picked) >= max_crops_per_id:
                        break
            if not progressed:
                break
            cursor += 1
        if len(picked) < min_crops_per_id:
            continue
        crops: list[np.ndarray] = []
        for img_path in picked:
            bgr = cv2.imread(str(img_path))
            if bgr is not None and bgr.size > 0:
                crops.append(cv2.resize(bgr, (192, 256), interpolation=cv2.INTER_AREA))
        if len(crops) >= min_crops_per_id:
            tracks[f"veri776|{vid:04d}"] = crops

    if not tracks:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"No eligible VeRi-776 training tracklets loaded from {veri_train_dir}",
        )
    return tracks


def train_and_export(
    *,
    vehicle_engine: Path = Path("models/trt/yolo11n_vn_v2.fp16.engine"),
    out_pt: Path = Path("models/osnet_ain_x0_5_vn.pt"),
    out_onnx: Path = Path("models/osnet_ain_x0_5_vn.onnx"),
    out_engine: Path = Path("models/trt/osnet_ain_x0_5_vn.fp16.engine"),
    out_openvino: Path = Path("models/openvino/osnet_ain_x0_5_vn.xml"),
    out_report: Path = Path("eval/results/M9_reid_train_and_parity.json"),
    teacher_onnx: Path = _TEACHER_ONNX,
    use_kd: bool = True,
    val_clips: tuple[Path, ...] = _VAL_CLIPS,
    veri_train_dir: Path | None = None,
    veri_max_crops_per_id: int = 32,
    init_pt: Path | None = None,
    lr: float = 1.2e-3,
    steps_per_epoch: int | None = None,
    epochs: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    th = _require_torch()
    if onnxslim is None:
        raise AppError(ErrorCode.CV_MODEL_001, "onnxslim is required for Re-ID ONNX export")
    from ops.export_nano import build_trt_engine, export_openvino_ir
    from traffic_vn.reid.osnet_model import OSNetAinDualPart, count_model_parameters

    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    if device.type == "cuda":
        th.set_float32_matmul_precision("high")

    raw_train_tracks = _extract_vn_train_tracklets(
        vehicle_engine, cache_path=_CACHE_DIR / "vn_train_tracklets.npz"
    )
    veri_id_count = 0
    if veri_train_dir is not None:
        veri_tracks = load_veri776_train_tracks(
            veri_train_dir,
            max_crops_per_id=veri_max_crops_per_id,
        )
        veri_id_count = len(veri_tracks)
        raw_train_tracks = {**raw_train_tracks, **veri_tracks}
    raw_val_tracks = _extract_vn_tracklets(
        vehicle_engine, clips=val_clips, cache_path=_CACHE_DIR / "vn_val_tracklets.npz"
    )
    train_tracks, val_tracks = split_tracklets_cross_session(
        raw_train_tracks,
        raw_val_tracks,
        val_sessions=_VAL_SESSION_IDS,
        test_sessions=_TEST_SESSION_IDS,
    )
    rng = random.Random(seed)
    aug_py_rng = random.Random(seed + 17)
    aug_torch_gen = th.Generator(device=device)
    aug_torch_gen.manual_seed(seed + 31)

    train_tids = sorted(train_tracks)
    val_tids = sorted(val_tracks)

    rkd_crops, rkd_teacher = _extract_rkd_teacher_cache(
        cache_path=_CACHE_DIR / "rkd_teacher_train.npz",
        teacher_onnx=teacher_onnx,
        use_kd=use_kd,
        excluded_sessions=_VAL_SESSION_IDS | _TEST_SESSION_IDS,
        seed=seed,
    )

    model = OSNetAinDualPart(num_classes=len(train_tids)).to(device)
    if init_pt is not None:
        if not init_pt.is_file():
            raise AppError(ErrorCode.CV_MODEL_001, f"Initial Re-ID checkpoint not found: {init_pt}")
        ckpt = th.load(init_pt, map_location="cpu", weights_only=True)
        src_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        cur_sd = model.state_dict()
        filtered_sd = {
            k: v
            for k, v in src_sd.items()
            if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)
        }
        model.load_state_dict(filtered_sd, strict=False)
    param_count = count_model_parameters(model)
    assert param_count <= 3_000_000, f"OSNet params {param_count} exceed 3.0M cap"
    kd_proj = nn.Linear(512, 512, bias=False).to(device)

    train_params = list(model.parameters()) + (list(kd_proj.parameters()) if use_kd else [])
    opt = th.optim.AdamW(train_params, lr=lr, weight_decay=5e-4)
    sched = th.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    p_k, k_k = 16, 4
    resolved_steps = (
        int(steps_per_epoch)
        if steps_per_epoch is not None
        else max(25, min(50, len(train_tids) // p_k))
    )
    mean_t = th.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = th.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    vn_idx_pool = [i for i, t in enumerate(train_tids) if not t.startswith("veri776|")]
    veri_idx_pool = [i for i, t in enumerate(train_tids) if t.startswith("veri776|")]

    # Pre-pack train & RKD crops into contiguous RGB NCHW uint8 buffers (0 per-step transpose)
    tid_ranges: list[list[int]] = []
    flat_pk_list: list[np.ndarray] = []
    for t in train_tids:
        pool = train_tracks[t]
        start_i = len(flat_pk_list)
        flat_pk_list.extend(pool)
        tid_ranges.append(list(range(start_i, len(flat_pk_list))))
    pk_rgb_u8 = np.ascontiguousarray(
        np.stack(flat_pk_list, axis=0)[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.uint8
    )
    rkd_rgb_u8 = (
        np.ascontiguousarray(rkd_crops[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.uint8)
        if len(rkd_crops) > 0
        else np.empty((0, 3, 256, 192), dtype=np.uint8)
    )
    print(
        f"[ReID] Preloaded pk={len(pk_rgb_u8)} (vn={len(vn_idx_pool)}, veri={len(veri_idx_pool)}) "
        f"rkd={len(rkd_rgb_u8)} steps/ep={resolved_steps}",
        flush=True,
    )

    best_score: tuple[float, float] = (-1.0, float("-inf"))
    best_state: dict[str, Any] | None = None
    last_loss = 0.0

    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        kd_proj.train()
        ep_loss_sum = th.zeros((), device=device)
        for _step in range(resolved_steps):
            opt.zero_grad(set_to_none=True)
            if vn_idx_pool and veri_idx_pool:
                n_vn = min(p_k // 2, len(vn_idx_pool))
                n_vr = min(p_k - n_vn, len(veri_idx_pool))
                chosen_idx = rng.sample(vn_idx_pool, n_vn) + rng.sample(veri_idx_pool, n_vr)
            else:
                chosen_idx = rng.sample(range(len(train_tids)), min(p_k, len(train_tids)))
            pk_indices: list[int] = []
            pk_labels: list[int] = []
            for tid_idx in chosen_idx:
                pk_indices.extend(rng.choices(tid_ranges[tid_idx], k=k_k))
                pk_labels.extend([tid_idx] * k_k)

            x_pk = (
                th.from_numpy(pk_rgb_u8[pk_indices]).to(device, dtype=th.float32, non_blocking=True)
                / 255.0
            )
            x_pk = _augment_gpu_batch(
                (x_pk - mean_t) / std_t,
                erase_p=0.45,
                py_rng=aug_py_rng,
                torch_gen=aug_torch_gen,
            )
            y_pk = th.tensor(pk_labels, dtype=th.long, device=device)

            # Pass 1 (PK): separate forward+backward keeps only one autograd graph in VRAM.
            with th.autocast("cuda", dtype=th.bfloat16, enabled=device.type == "cuda"):
                emb_bf, fg_bf, fu_bf, fl_bf, logits_bf, _ = model.forward_train(x_pk)
            emb = emb_bf.float()
            fg = fg_bf.float()
            fu = fu_bf.float()
            fl = fl_bf.float()
            logits = logits_bf.float()

            loss_id = F.cross_entropy(logits * 16.0, y_pk, label_smoothing=0.1)
            loss_tri = _batch_hard_soft_triplet(emb, y_pk) + 0.25 * (
                _batch_hard_soft_triplet(fg, y_pk)
                + _batch_hard_soft_triplet(fu, y_pk)
                + _batch_hard_soft_triplet(fl, y_pk)
            )
            diff_mask = y_pk.unsqueeze(0) != y_pk.unsqueeze(1)
            sim_pk = emb @ emb.t()
            loss_decorr = 0.10 * (sim_pk[diff_mask] ** 2).mean() if bool(diff_mask.any()) else 0.0
            loss_pk = loss_id + loss_tri + loss_decorr
            loss_pk.backward()  # type: ignore[no-untyped-call, unused-ignore]

            # Pass 2 (RKD + Cosine KD from ResNet34-VeRi776 on train-only crops).
            loss_kd = th.zeros((), device=device)
            if use_kd and len(rkd_rgb_u8) >= 32:
                kd_idx = rng.sample(range(len(rkd_rgb_u8)), min(64, len(rkd_rgb_u8)))
                x_kd = (
                    th.from_numpy(rkd_rgb_u8[kd_idx]).to(
                        device, dtype=th.float32, non_blocking=True
                    )
                    / 255.0
                )
                x_kd = _augment_gpu_batch(
                    (x_kd - mean_t) / std_t,
                    erase_p=0.25,
                    py_rng=aug_py_rng,
                    torch_gen=aug_torch_gen,
                )
                emb_t = th.from_numpy(rkd_teacher[kd_idx]).to(
                    device, dtype=th.float32, non_blocking=True
                )
                with th.autocast("cuda", dtype=th.bfloat16, enabled=device.type == "cuda"):
                    emb_s_bf = model(x_kd)
                    proj_s_raw = kd_proj(emb_s_bf)
                emb_s = emb_s_bf.float()
                proj_s = F.normalize(proj_s_raw.float(), p=2, dim=1)
                s_s = emb_s @ emb_s.t()
                s_t = emb_t @ emb_t.t()
                loss_rkd = F.smooth_l1_loss(s_s, s_t)
                loss_cos = (1.0 - (proj_s * emb_t).sum(dim=1)).mean()
                loss_kd = 0.6 * loss_rkd + 0.4 * loss_cos
                loss_kd.backward()  # type: ignore[no-untyped-call, unused-ignore]

            opt.step()
            ep_loss_sum = ep_loss_sum + loss_pk.detach().float() + loss_kd.detach().float()

        sched.step()
        last_loss = float(ep_loss_sum.item()) / float(resolved_steps)
        ep_sec = time.perf_counter() - t_ep
        if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
            r1, margin, col = _eval_reid_rank1_margin(model, val_tracks, device)
            print(
                f"[ReID ep {ep + 1:02d}/{epochs}] loss={last_loss:.4f} ({ep_sec:.2f}s) "
                f"val_r1={r1:.4f} margin={margin:.4f} col={col}",
                flush=True,
            )
            if not col and (r1, margin) > best_score:
                best_score = (r1, margin)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif (ep + 1) % 2 == 0:
            print(
                f"[ReID ep {ep + 1:02d}/{epochs}] loss={last_loss:.4f} ({ep_sec:.2f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    val_rank1, val_margin, val_collapsed = _eval_reid_rank1_margin(model, val_tracks, device)
    assert not val_collapsed, "Trained Re-ID model collapsed on held-out VN tracklets"

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    th.save({"model": model.state_dict(), "param_count": param_count}, out_pt)

    # Export dynamic ONNX + onnxslim
    model_cpu = OSNetAinDualPart(num_classes=len(train_tids)).eval()
    model_cpu.load_state_dict(model.state_dict())
    del model, kd_proj, opt
    if device.type == "cuda":
        th.cuda.empty_cache()
    dummy = th.randn(1, 3, 256, 192, dtype=th.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    th.onnx.export(
        model_cpu,
        (dummy,),
        str(out_onnx),
        input_names=["images"],
        output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    slimmed = onnxslim.slim(onnx.load(str(out_onnx)))
    onnx.save(slimmed, str(out_onnx))
    onnx_params = count_onnx_params(out_onnx)
    check_nano_budget(onnx_params, out_onnx, hard_cap=3_000_000)

    # Export TensorRT FP16 engine (B=1..32, 256x192) & OpenVINO IR
    build_trt_engine(
        out_onnx,
        out_engine,
        precision="fp16",
        min_batch=1,
        opt_batch=8,
        max_batch=32,
        imgsz_hw=(256, 192),
    )
    export_openvino_ir(out_onnx, out_openvino)

    # CV_MODEL_004 Cosine Parity Verification across PyTorch, ONNX CUDA, TRT FP16, OpenVINO CPU
    test_crops = [val_tracks[t][0] for t in sorted(val_tracks)[:32]]
    if len(test_crops) < 32:
        test_crops = (test_crops * 32)[:32]
    x_np = prepare_reid_batch_nchw(test_crops)
    with th.no_grad():
        pt_embs = model_cpu(th.from_numpy(x_np)).numpy()

    emb_onnx = NanoReIDEmbedder(out_onnx, backend="onnx_cpu", hard_cap=3_000_000)
    emb_trt = NanoReIDEmbedder(out_engine, backend="trt_fp16", hard_cap=3_000_000)
    emb_ov = NanoReIDEmbedder(out_openvino, backend="openvino_cpu", hard_cap=3_000_000)

    onnx_embs = emb_onnx.predict_batch(test_crops)
    trt_embs = emb_trt.predict_batch(test_crops)
    ov_embs = emb_ov.predict_batch(test_crops)

    cos_pt_onnx = (pt_embs * onnx_embs).sum(axis=1)
    cos_trt_onnx = (trt_embs * onnx_embs).sum(axis=1)
    cos_ov_onnx = (ov_embs * onnx_embs).sum(axis=1)

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "param_count_pt": param_count,
        "param_count_onnx": onnx_params,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "engine_size_mb": round(out_engine.stat().st_size / (1024.0 * 1024.0), 4),
        "train_tracklet_ids": len(train_tids),
        "vn_train_tracklet_ids": len(vn_idx_pool),
        "veri_train_tracklet_ids": veri_id_count,
        "val_tracklet_ids": len(val_tids),
        "rkd_crops": int(len(rkd_crops)),
        "final_loss": round(last_loss, 4),
        "val_rank1": val_rank1,
        "val_pos_neg_cos_margin": val_margin,
        "val_collapsed": val_collapsed,
        "parity_pt_vs_onnx_min_cos": round(float(np.min(cos_pt_onnx)), 6),
        "parity_pt_vs_onnx_mean_cos": round(float(np.mean(cos_pt_onnx)), 6),
        "parity_trt_fp16_vs_onnx_min_cos": round(float(np.min(cos_trt_onnx)), 6),
        "parity_trt_fp16_vs_onnx_mean_cos": round(float(np.mean(cos_trt_onnx)), 6),
        "parity_openvino_vs_onnx_min_cos": round(float(np.min(cos_ov_onnx)), 6),
        "parity_openvino_vs_onnx_mean_cos": round(float(np.mean(cos_ov_onnx)), 6),
        "passed": (
            not val_collapsed
            and float(np.mean(cos_pt_onnx)) >= 0.999
            and float(np.min(cos_trt_onnx)) >= 0.995
            and float(np.min(cos_ov_onnx)) >= 0.999
        ),
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    rep = train_and_export()
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
