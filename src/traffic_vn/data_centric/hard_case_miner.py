"""Data-centric HardCaseMiner selecting high-value train/val frames without test leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import imagehash
import numpy as np
from PIL import Image

from traffic_vn.data_centric.hash_utils import cross_hamming_match, hex_hashes_to_uint8
from traffic_vn.detectors.base import BaseDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import ClipManifestItem, Detection, MinedFrameItem, MinerConfig
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack


@dataclass(slots=True)
class _CandidateFrame:
    clip: ClipManifestItem
    split: Literal["train", "val"]
    frame_idx: int
    timestamp_sec: float
    score: float
    phash: str


def _count_dense_motorbike_pairs(dets: Sequence[Detection]) -> int:
    motos = [d.xyxy for d in dets if d.class_id == 0 and d.conf >= 0.25]
    n = len(motos)
    if n < 2:
        return 0
    dense = 0
    for i in range(n):
        ax1, ay1, ax2, ay2 = motos[i]
        aw = max(1.0, ax2 - ax1)
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        area_a = aw * max(1.0, ay2 - ay1)
        for j in range(i + 1, n):
            bx1, by1, bx2, by2 = motos[j]
            bw = max(1.0, bx2 - bx1)
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            area_b = bw * max(1.0, by2 - by1)

            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = area_a + area_b - inter
            iou = inter / union if union > 0.0 else 0.0

            pairwise_avg_w = 0.5 * (aw + bw)
            dist = float(np.hypot(acx - bcx, acy - bcy))
            if iou >= 0.15 or dist < 1.2 * pairwise_avg_w:
                dense += 1
    return dense


def _frame_phash(frame_bgr: np.ndarray) -> str:
    h, w = frame_bgr.shape[:2]
    small = (
        cv2.resize(frame_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        if max(h, w) > 128
        else frame_bgr
    )
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return str(imagehash.phash(Image.fromarray(rgb), hash_size=8))


def _mine_clip_candidates(
    clip: ClipManifestItem,
    clip_path: Path,
    detector: BaseDetector,
    cfg: MinerConfig,
) -> list[_CandidateFrame]:
    if clip.split == "test":
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"HardCaseMiner refuses hold-out test clip {clip.clip_id!r}",
        )
    split: Literal["train", "val"] = "train" if clip.split == "train" else "val"

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise AppError(ErrorCode.CV_INGEST_001, f"Cannot open clip for mining: {clip_path}")

    tracker = BaselineByteTrack(effective_fps=clip.fps)
    frame_wh = (clip.width, clip.height)
    x_min, x_max = 0.05 * clip.width, 0.95 * clip.width
    y_min, y_max = 0.05 * clip.height, 0.95 * clip.height

    prev_interior_ids: set[int] = set()
    track_break_by_frame: dict[int, int] = defaultdict(int)
    raw_candidates: list[tuple[int, float, str]] = []
    last_seen_frame: dict[int, int] = {}

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts_ms = round(frame_idx * 1000.0 / max(1.0, clip.fps))
        dets = detector.predict(frame)
        tracks = tracker.update(dets, frame_idx=frame_idx, ts_ms=ts_ms, frame_wh=frame_wh)

        curr_ids = {t.track_id for t in tracks}
        for t in tracks:
            last_seen_frame[t.track_id] = frame_idx

        disappeared = prev_interior_ids - curr_ids
        for tid in disappeared:
            last_f = last_seen_frame.get(tid, max(0, frame_idx - 1))
            track_break_by_frame[last_f] += 1

        next_interior: set[int] = set()
        for t in tracks:
            cx = 0.5 * (t.xyxy[0] + t.xyxy[2])
            cy = 0.5 * (t.xyxy[1] + t.xyxy[3])
            if x_min <= cx <= x_max and y_min <= cy <= y_max:
                next_interior.add(t.track_id)
        prev_interior_ids = next_interior

        if frame_idx % cfg.sample_step == 0:
            low_conf = sum(1 for d in dets if 0.25 <= d.conf < 0.55)
            dense_moto = _count_dense_motorbike_pairs(dets)
            base_score = cfg.alpha_low_conf * low_conf + cfg.gamma_dense_motorbike * dense_moto
            raw_candidates.append((frame_idx, base_score, _frame_phash(frame)))

        frame_idx += 1
    cap.release()

    candidates: list[_CandidateFrame] = []
    for f_idx, base_score, phash in raw_candidates:
        # Aggregate any track breaks in the [f_idx, f_idx + sample_step) window
        breaks = sum(track_break_by_frame.get(k, 0) for k in range(f_idx, f_idx + cfg.sample_step))
        total_score = base_score + cfg.beta_track_break * breaks
        candidates.append(
            _CandidateFrame(
                clip=clip,
                split=split,
                frame_idx=f_idx,
                timestamp_sec=clip.start_sec + f_idx / max(1.0, clip.fps),
                score=float(total_score),
                phash=phash,
            )
        )
    return candidates


def _select_split_frames(
    candidates: list[_CandidateFrame],
    budget: int,
    cfg: MinerConfig,
    existing_phashes: np.ndarray,
) -> tuple[list[tuple[_CandidateFrame, Literal["hard", "uniform"]]], np.ndarray]:
    if not candidates or budget <= 0:
        return [], existing_phashes

    hard_target = round(budget * cfg.hard_fraction)
    selected: list[tuple[_CandidateFrame, Literal["hard", "uniform"]]] = []
    selected_by_clip: dict[str, list[int]] = defaultdict(list)
    seen_phashes = existing_phashes

    def _can_keep(cand: _CandidateFrame) -> bool:
        for prev_f in selected_by_clip[cand.clip.clip_id]:
            if abs(cand.frame_idx - prev_f) < cfg.min_frame_gap:
                return False
        if cfg.phash_min_dist > 0 and len(seen_phashes) > 0:
            q_arr = hex_hashes_to_uint8([cand.phash], num_bytes=8)
            if (
                cross_hamming_match(q_arr, seen_phashes, max_dist=cfg.phash_min_dist - 1)
                is not None
            ):
                return False
        return True

    def _add(cand: _CandidateFrame, reason: Literal["hard", "uniform"]) -> None:
        nonlocal seen_phashes
        selected.append((cand, reason))
        selected_by_clip[cand.clip.clip_id].append(cand.frame_idx)
        q_arr = hex_hashes_to_uint8([cand.phash], num_bytes=8)
        seen_phashes = np.vstack([seen_phashes, q_arr]) if len(seen_phashes) > 0 else q_arr

    # 1. Hard frames sorted by descending score
    for cand in sorted(candidates, key=lambda c: (-c.score, c.clip.clip_id, c.frame_idx)):
        if len(selected) >= hard_target:
            break
        if _can_keep(cand):
            _add(cand, "hard")

    # 2. Uniform stratified fill across remaining candidates
    if len(selected) < budget:
        step = max(1, len(candidates) // max(1, budget - len(selected)))
        for cand in candidates[::step]:
            if len(selected) >= budget:
                break
            if _can_keep(cand):
                _add(cand, "uniform")
        if len(selected) < budget:
            for cand in candidates:
                if len(selected) >= budget:
                    break
                if _can_keep(cand):
                    _add(cand, "uniform")

    return selected, seen_phashes


def mine_hard_cases(
    clips: Sequence[ClipManifestItem],
    clips_dir: Path,
    out_dir: Path,
    detector: BaseDetector,
    cfg: MinerConfig | None = None,
) -> list[MinedFrameItem]:
    """Mine hard and uniform frames from train/val clips and save mining_manifest.json."""
    config = cfg or MinerConfig()
    for clip in clips:
        if clip.split == "test":
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Hold-out test clip {clip.clip_id!r} passed to mine_hard_cases",
            )

    train_cands: list[_CandidateFrame] = []
    val_cands: list[_CandidateFrame] = []
    for clip in clips:
        clip_path = clips_dir / f"{clip.clip_id}.mp4"
        cands = _mine_clip_candidates(clip, clip_path, detector, config)
        if clip.split == "train":
            train_cands.extend(cands)
        else:
            val_cands.extend(cands)

    if not train_cands or not val_cands:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Miner requires non-empty train ({len(train_cands)}) "
            f"and val ({len(val_cands)}) candidates",
        )

    empty_hashes = np.empty((0, 8), dtype=np.uint8)
    train_sel, train_hashes = _select_split_frames(
        train_cands, config.max_train_frames, config, empty_hashes
    )
    # Cross-split pHash protection: prevent any val frame within phash_min_dist of train
    val_sel, _ = _select_split_frames(val_cands, config.max_val_frames, config, train_hashes)

    selected_by_clip: dict[str, dict[int, tuple[_CandidateFrame, Literal["hard", "uniform"]]]] = (
        defaultdict(dict)
    )
    for cand, reason in train_sel + val_sel:
        selected_by_clip[cand.clip.clip_id][cand.frame_idx] = (cand, reason)

    manifest_items: list[MinedFrameItem] = []
    for clip_id, targets in selected_by_clip.items():
        clip_path = clips_dir / f"{clip_id}.mp4"
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            raise AppError(ErrorCode.CV_INGEST_001, f"Cannot reopen clip for export: {clip_path}")
        max_target_idx = max(targets)
        f_idx = 0
        while f_idx <= max_target_idx:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            hit = targets.get(f_idx)
            if hit is not None:
                cand, reason = hit
                rel_path = (
                    Path("images") / cand.split / f"{cand.clip.clip_id}_f{cand.frame_idx:06d}.jpg"
                )
                dst_path = out_dir / rel_path
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                sha = hashlib.sha256(dst_path.read_bytes()).hexdigest()
                manifest_items.append(
                    MinedFrameItem(
                        image_relpath=rel_path.as_posix(),
                        split=cand.split,
                        clip_id=cand.clip.clip_id,
                        source_file_id=cand.clip.source_file_id,
                        session_id=cand.clip.session_id,
                        frame_idx=cand.frame_idx,
                        timestamp_sec=round(cand.timestamp_sec, 3),
                        score=round(cand.score, 4),
                        sampling_reason=reason,
                        sha256=sha,
                        phash=cand.phash,
                    )
                )
            f_idx += 1
        cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mining_manifest.json").write_text(
        json.dumps([m.model_dump(mode="json") for m in manifest_items], indent=2),
        encoding="utf-8",
    )
    return manifest_items


def main(argv: Sequence[str] | None = None) -> int:
    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector

    parser = argparse.ArgumentParser(
        description="Run Data-Centric HardCaseMiner on train/val clips."
    )
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared/vn_vehicle_ft"))
    parser.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    parser.add_argument("--max-train", type=int, default=1200)
    parser.add_argument("--max-val", type=int, default=300)
    args = parser.parse_args(argv)

    raw_clips = json.loads(args.clips_manifest.read_text(encoding="utf-8"))
    clips = [
        ClipManifestItem.model_validate(item)
        for item in raw_clips
        if item.get("split") in {"train", "val"}
    ]
    det = OnnxNanoDetector(args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    det.warmup(2)
    cfg = MinerConfig(max_train_frames=args.max_train, max_val_frames=args.max_val)
    mined = mine_hard_cases(clips, args.clips_manifest.parent, args.out_dir, det, cfg)
    print(json.dumps({"mined_total": len(mined)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
