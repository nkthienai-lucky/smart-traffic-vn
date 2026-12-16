"""Real-world 20-camera Vehicle Re-ID benchmark on the VeRi-776 test split.

Whether a result is zero-shot depends on the model: OSNet-AIN v3 is trained on VeRi-776
`image_train` (in-domain), and v1/v2 are distilled from a VeRi-776-trained teacher.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from traffic_vn.reid.embedder import NanoReIDEmbedder, detect_embedding_collapse  # noqa: E402
from traffic_vn.schemas import EdgeRuntimeBackend  # noqa: E402


@dataclass(frozen=True, slots=True)
class VeriSample:
    """Metadata parsed from a VeRi-776 image filename (`<vid>_<cam>_<frame>_<idx>.jpg`)."""

    path: Path
    vehicle_id: int
    camera_id: str
    frame_id: int


def parse_veri776_filename(path: Path) -> VeriSample:
    """Parse a VeRi-776 filename like `0002_c002_00030600_0.jpg`."""
    parts = path.stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Invalid VeRi-776 filename format: {path.name!r}")
    vid_str, cam_str, frame_str = parts[0], parts[1], parts[2]
    if not cam_str.startswith("c") or not cam_str[1:].isdigit():
        raise ValueError(f"Invalid VeRi-776 camera token {cam_str!r} in {path.name!r}")
    return VeriSample(
        path=path,
        vehicle_id=int(vid_str),
        camera_id=cam_str,
        frame_id=int(frame_str),
    )


def load_veri776_split(split_dir: Path) -> list[VeriSample]:
    """Load and sort valid VeRi-776 samples from a query or gallery directory."""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing VeRi-776 directory: {split_dir}")
    samples: list[VeriSample] = []
    for img_path in sorted(split_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            samples.append(parse_veri776_filename(img_path))
    if not samples:
        raise FileNotFoundError(f"No VeRi-776 images found under {split_dir}")
    return samples


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def evaluate_reid_retrieval(
    query_embs: np.ndarray,
    query_vids: Sequence[int],
    query_cams: Sequence[str],
    gallery_embs: np.ndarray,
    gallery_vids: Sequence[int],
    gallery_cams: Sequence[str],
    *,
    exclude_same_cam_same_id: bool = True,
) -> dict[str, Any]:
    """Evaluate cross-camera CMC (Rank-1/5/10), mAP, and pos-neg cosine margin."""
    q_mat = _l2_normalize(query_embs)
    g_mat = _l2_normalize(gallery_embs)
    if len(q_mat) != len(query_vids) or len(q_mat) != len(query_cams):
        raise ValueError("Query embeddings and metadata lengths must match")
    if len(g_mat) != len(gallery_vids) or len(g_mat) != len(gallery_cams):
        raise ValueError("Gallery embeddings and metadata lengths must match")

    g_vid_arr = np.asarray(gallery_vids, dtype=np.int64)
    g_cam_arr = np.asarray(gallery_cams)
    sim_mat = q_mat @ g_mat.T

    rank1_hits = 0
    rank5_hits = 0
    rank10_hits = 0
    aps: list[float] = []
    pos_sum = 0.0
    pos_cnt = 0
    neg_sum = 0.0
    neg_cnt = 0
    valid_queries = 0

    for i in range(len(q_mat)):
        q_vid = int(query_vids[i])
        q_cam = query_cams[i]
        same_vid = g_vid_arr == q_vid
        if exclude_same_cam_same_id:
            valid_mask = ~(same_vid & (g_cam_arr == q_cam))
        else:
            valid_mask = np.ones(len(g_vid_arr), dtype=bool)

        pos_mask = same_vid & valid_mask
        if not np.any(pos_mask):
            continue

        valid_queries += 1
        row_sim = sim_mat[i]
        pos_vals = row_sim[pos_mask]
        neg_vals = row_sim[(~same_vid) & valid_mask]
        pos_sum += float(np.sum(pos_vals))
        pos_cnt += int(pos_vals.size)
        neg_sum += float(np.sum(neg_vals))
        neg_cnt += int(neg_vals.size)

        valid_indices = np.flatnonzero(valid_mask)
        valid_sims = row_sim[valid_indices]
        order = valid_indices[np.argsort(-valid_sims, kind="mergesort")]
        matches = g_vid_arr[order] == q_vid

        if bool(matches[0]):
            rank1_hits += 1
        if bool(np.any(matches[:5])):
            rank5_hits += 1
        if bool(np.any(matches[:10])):
            rank10_hits += 1

        pos_ranks = np.flatnonzero(matches)
        precisions = (np.arange(pos_ranks.size, dtype=np.float64) + 1.0) / (
            pos_ranks.astype(np.float64) + 1.0
        )
        aps.append(float(np.mean(precisions)))

    if valid_queries == 0:
        raise ValueError("No queries have valid cross-camera gallery matches")

    pos_mean = pos_sum / float(max(1, pos_cnt))
    neg_mean = neg_sum / float(max(1, neg_cnt))
    sample_rows = q_mat[: min(len(q_mat), 512)]
    return {
        "valid_queries": valid_queries,
        "gallery_size": len(g_mat),
        "rank1": round(rank1_hits / float(valid_queries), 4),
        "rank5": round(rank5_hits / float(valid_queries), 4),
        "rank10": round(rank10_hits / float(valid_queries), 4),
        "mAP": round(float(np.mean(aps)), 4),
        "pos_mean_cos": round(pos_mean, 4),
        "neg_mean_cos": round(neg_mean, 4),
        "pos_neg_cos_margin": round(pos_mean - neg_mean, 4),
        "collapsed": detect_embedding_collapse(sample_rows),
    }


def _extract_embeddings(
    embedder: NanoReIDEmbedder,
    samples: Sequence[VeriSample],
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    embedder.warmup(1)
    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(samples), batch_size):
        batch_samples = samples[start : start + batch_size]
        imgs: list[np.ndarray] = []
        for s in batch_samples:
            bgr = cv2.imread(str(s.path))
            if bgr is None:
                raise RuntimeError(f"Failed reading VeRi-776 image: {s.path}")
            imgs.append(bgr)
        chunks.append(embedder.predict_batch(imgs))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    embs = np.vstack(chunks) if chunks else np.empty((0, embedder.emb_dim), dtype=np.float32)
    per_img_ms = elapsed_ms / float(max(1, len(samples)))
    return embs, per_img_ms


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="20-camera VeRi-776 cross-camera benchmark for Nano Re-ID models."
    )
    parser.add_argument(
        "--veri-dir",
        type=Path,
        default=Path("data/raw/veri776/VeRi"),
    )
    parser.add_argument(
        "--v1-onnx",
        type=Path,
        default=Path("models/osnet_ain_x0_5_vn.onnx"),
    )
    parser.add_argument(
        "--v2-onnx",
        type=Path,
        default=Path("models/osnet_ain_x0_5_vn_v2.onnx"),
    )
    parser.add_argument(
        "--v2-trt",
        type=Path,
        default=Path("models/trt/osnet_ain_x0_5_vn_v2.fp16.engine"),
    )
    parser.add_argument("--v3-onnx", type=Path, default=None)
    parser.add_argument("--v3-trt", type=Path, default=None)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/m15_veri776_real_reid_benchmark.json"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    queries = load_veri776_split(args.veri_dir / "image_query")
    gallery = load_veri776_split(args.veri_dir / "image_test")
    q_vids = [s.vehicle_id for s in queries]
    q_cams = [s.camera_id for s in queries]
    g_vids = [s.vehicle_id for s in gallery]
    g_cams = [s.camera_id for s in gallery]

    candidates: list[tuple[str, Path, EdgeRuntimeBackend]] = [
        ("osnet_v1_m9_onnx_cuda", args.v1_onnx, "onnx_cuda"),
        ("osnet_v2_m14b_onnx_cuda", args.v2_onnx, "onnx_cuda"),
    ]
    if args.v2_trt.is_file():
        candidates.append(("osnet_v2_m14b_trt_fp16", args.v2_trt, "trt_fp16"))
    if args.v3_onnx is not None and args.v3_onnx.is_file():
        candidates.append(("osnet_v3_m18_onnx_cuda", args.v3_onnx, "onnx_cuda"))
    if args.v3_trt is not None and args.v3_trt.is_file():
        candidates.append(("osnet_v3_m18_trt_fp16", args.v3_trt, "trt_fp16"))

    models_out: dict[str, Any] = {}
    for label, model_path, backend in candidates:
        embedder = NanoReIDEmbedder(model_path, backend=backend, max_batch_size=32)
        q_embs, q_ms = _extract_embeddings(embedder, queries, batch_size=32)
        g_embs, g_ms = _extract_embeddings(embedder, gallery, batch_size=32)
        metrics = evaluate_reid_retrieval(
            q_embs,
            q_vids,
            q_cams,
            g_embs,
            g_vids,
            g_cams,
            exclude_same_cam_same_id=True,
        )
        models_out[label] = {
            "model_path": str(model_path),
            "backend": backend,
            "param_count": embedder.param_count,
            "mean_ms_per_crop_query": round(q_ms, 4),
            "mean_ms_per_crop_gallery": round(g_ms, 4),
            **metrics,
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "dataset": "VeRi-776 (real-world 20-camera test split, cross-camera)",
        "query_images": len(queries),
        "gallery_images": len(gallery),
        "unique_test_vehicles": len(set(q_vids)),
        "cameras_in_test": len(set(g_cams)),
        "models": models_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
