"""Dual-Prototype Tracklet Pooling & Occlusion-Aware Part Similarity (zero torch)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traffic_vn.schemas import ReidConfig


@dataclass(frozen=True, slots=True)
class TrackletPrototype:
    """Aggregated Re-ID representation for a single-camera tracklet."""

    track_id: int
    emb: np.ndarray
    alt_emb: np.ndarray | None
    part_vis: tuple[float, float]
    attr_hist: np.ndarray | None
    mean_quality: float
    sample_count: int


def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


def part_aware_cosine_sim(
    q: np.ndarray,
    p: np.ndarray,
    *,
    part_vis_q: tuple[float, float] = (1.0, 1.0),
    part_vis_p: tuple[float, float] = (1.0, 1.0),
    occ_threshold: float = 0.40,
) -> float:
    """Compute Re-ID cosine similarity down-weighting heavily occluded upper/lower strips.

    Layout matches OSNetAinDualPart (`[0:256]` global, `[256:384]` upper, `[384:512]` lower).
    When both parts are visible (`>= occ_threshold`), returns exact full 512-d dot product.
    """
    q_arr = np.asarray(q, dtype=np.float32)
    p_arr = np.asarray(p, dtype=np.float32)
    if q_arr.size < 512 or p_arr.size < 512:
        n1 = float(np.linalg.norm(q_arr))
        n2 = float(np.linalg.norm(p_arr))
        return float(np.dot(q_arr, p_arr) / max(1e-12, n1 * n2))

    v_up = min(float(part_vis_q[0]), float(part_vis_p[0]))
    v_lo = min(float(part_vis_q[1]), float(part_vis_p[1]))
    if v_up >= occ_threshold and v_lo >= occ_threshold:
        return float(np.clip(np.dot(q_arr, p_arr), -1.0, 1.0))

    w_g = 1.0
    w_u = 1.0 if v_up >= occ_threshold else 0.15
    w_l = 1.0 if v_lo >= occ_threshold else 0.15
    q_w = np.concatenate([q_arr[:256] * w_g, q_arr[256:384] * w_u, q_arr[384:512] * w_l])
    p_w = np.concatenate([p_arr[:256] * w_g, p_arr[256:384] * w_u, p_arr[384:512] * w_l])
    denom = float(np.linalg.norm(q_w) * np.linalg.norm(p_w))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(q_w, p_w) / denom, -1.0, 1.0))


@dataclass(slots=True)
class _ObsRecord:
    emb: np.ndarray
    quality: float
    part_vis: tuple[float, float]
    attr_hist: np.ndarray | None


class DualPrototypePooler:
    """Maintains top-K quality-weighted primary prototype plus Viewpoint Bank alt prototype."""

    def __init__(self, cfg: ReidConfig | None = None, *, softmax_gamma: float = 3.0) -> None:
        self._cfg = cfg or ReidConfig()
        self._gamma = float(softmax_gamma)
        self._obs: dict[int, list[_ObsRecord]] = {}

    def add_observation(
        self,
        track_id: int,
        emb: np.ndarray,
        *,
        quality: float,
        part_vis: tuple[float, float] = (1.0, 1.0),
        attr_hist: np.ndarray | None = None,
    ) -> TrackletPrototype:
        vec = _norm_vec(np.asarray(emb, dtype=np.float32))
        buf = self._obs.setdefault(int(track_id), [])
        buf.append(
            _ObsRecord(
                emb=vec,
                quality=float(np.clip(quality, 0.0, 1.0)),
                part_vis=part_vis,
                attr_hist=attr_hist.astype(np.float32) if attr_hist is not None else None,
            )
        )
        if len(buf) > self._cfg.max_keyframes_per_track:
            buf.sort(key=lambda r: r.quality, reverse=True)
            del buf[self._cfg.max_keyframes_per_track :]
        return self.get_prototype(int(track_id))

    def get_prototype(self, track_id: int) -> TrackletPrototype:
        buf = self._obs.get(int(track_id), [])
        if not buf:
            raise KeyError(f"Tracklet {track_id} has no Re-ID observations")
        qs = np.asarray([r.quality for r in buf], dtype=np.float64)
        scaled = self._gamma * (qs - float(np.max(qs)))
        weights = np.exp(scaled)
        weights /= float(np.sum(weights))

        embs = np.stack([r.emb for r in buf], axis=0).astype(np.float64)
        primary = _norm_vec((weights[:, None] * embs).sum(axis=0))

        # Secondary Viewpoint Bank: strongest high-quality obs orthogonal to primary.
        alt: np.ndarray | None = None
        best_alt_q = -1.0
        for r in buf:
            if r.quality < self._cfg.alt_proto_min_quality:
                continue
            cos_p = float(np.dot(r.emb, primary))
            if cos_p < self._cfg.alt_proto_cos_thres and r.quality > best_alt_q:
                best_alt_q = r.quality
                alt = r.emb

        v_up = sum(float(w) * r.part_vis[0] for w, r in zip(weights, buf, strict=True))
        v_lo = sum(float(w) * r.part_vis[1] for w, r in zip(weights, buf, strict=True))

        attr_items = [
            (float(w), r.attr_hist)
            for w, r in zip(weights, buf, strict=True)
            if r.attr_hist is not None
        ]
        mean_attr: np.ndarray | None = None
        if attr_items:
            w_sum = sum(w for w, _ in attr_items)
            acc = sum((w / max(1e-9, w_sum)) * a for w, a in attr_items)
            mean_attr = np.asarray(acc, dtype=np.float32)

        return TrackletPrototype(
            track_id=int(track_id),
            emb=primary,
            alt_emb=alt,
            part_vis=(round(v_up, 4), round(v_lo, 4)),
            attr_hist=mean_attr,
            mean_quality=round(float(np.mean(qs)), 4),
            sample_count=len(buf),
        )

    def prune_stale_tracks(self, active_ids: set[int]) -> None:
        for tid in [k for k in self._obs if k not in active_ids]:
            self._obs.pop(tid, None)
