"""Online & Offline Multi-Modal MTMC Associators (Confirmed Plate, Fuzzy OCR, Dual-Part Re-ID)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from traffic_vn.data_centric.taxonomy import normalize_canonical_class_name
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.mtmc.gallery import GalleryHit, StreamingVectorGallery
from traffic_vn.mtmc.ocr_fusion import (
    class_compatibility_penalty,
    normalize_plate_text,
    vn_ocr_confusion_distance,
)
from traffic_vn.mtmc.topology import SpatioTemporalGraph, StCheckResult
from traffic_vn.reid.attributes import bhattacharyya_distance
from traffic_vn.reid.pooling import part_aware_cosine_sim
from traffic_vn.schemas import (
    GlobalTrackLink,
    MtmcConfig,
    PlateAnomalyEvent,
    TrackPlateState,
)


@dataclass(frozen=True, slots=True)
class TrackletObservation:
    """Normalized per-tracklet payload consumed by Online & Offline MTMC associators."""

    uid: str
    camera_id: str
    track_id: int
    class_name: str
    t_start_ms: int
    t_end_ms: int
    emb: np.ndarray
    alt_emb: np.ndarray | None = None
    part_vis: tuple[float, float] = (1.0, 1.0)
    attr_hist: np.ndarray | None = None
    world_xy_m: tuple[float, float] | None = None
    world_samples: tuple[tuple[int, tuple[float, float]], ...] = ()
    quality: float = 0.7
    plate_state: TrackPlateState | None = None
    exit_zone_id: str | None = None
    entry_zone_id: str | None = None


def _sorted_world_samples(
    samples: tuple[tuple[int, tuple[float, float]], ...],
) -> tuple[tuple[int, tuple[float, float]], ...] | list[tuple[int, tuple[float, float]]]:
    for idx in range(len(samples) - 1):
        if samples[idx][0] > samples[idx + 1][0]:
            return sorted(samples, key=lambda item: item[0])
    return samples


def _sync_world_pair(
    a: TrackletObservation,
    b: TrackletObservation,
    *,
    max_dt_ms: int = 600,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Select synchronized world `(xy_a, xy_b)` pair via O(S_a + S_b) two-pointer scan."""
    if a.world_samples and b.world_samples:
        sa = _sorted_world_samples(a.world_samples)
        sb = _sorted_world_samples(b.world_samples)
        ia = 0
        ib = 0
        na = len(sa)
        nb = len(sb)
        best_dt: int | None = None
        best_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
        while ia < na and ib < nb:
            ta, wa = sa[ia]
            tb, wb = sb[ib]
            dt = abs(ta - tb)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_pair = (wa, wb)
                if dt == 0:
                    break
            if ta <= tb:
                ia += 1
            else:
                ib += 1
        if best_pair is not None and best_dt is not None and best_dt <= max_dt_ms:
            return best_pair
        return (None, None)
    return (a.world_xy_m, b.world_xy_m)


def _compatible_classes(class_name: str) -> list[str]:
    norm = normalize_canonical_class_name(class_name)
    if norm in {"car", "bus", "truck"}:
        return ["car", "bus", "truck"]
    if norm in {"motorbike", "bicycle"}:
        return ["motorbike", "bicycle"]
    return ["person"]


def _obs_pair_sim(
    q: TrackletObservation,
    hit_emb: np.ndarray,
    hit_alt: np.ndarray | None,
    hit_vis: tuple[float, float],
) -> float:
    s1 = part_aware_cosine_sim(q.emb, hit_emb, part_vis_q=q.part_vis, part_vis_p=hit_vis)
    if hit_alt is not None:
        s1 = max(
            s1, part_aware_cosine_sim(q.emb, hit_alt, part_vis_q=q.part_vis, part_vis_p=hit_vis)
        )
    if q.alt_emb is not None:
        s1 = max(
            s1, part_aware_cosine_sim(q.alt_emb, hit_emb, part_vis_q=q.part_vis, part_vis_p=hit_vis)
        )
        if hit_alt is not None:
            s1 = max(
                s1,
                part_aware_cosine_sim(
                    q.alt_emb, hit_alt, part_vis_q=q.part_vis, part_vis_p=hit_vis
                ),
            )
    return float(s1)


def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


class OnlineMtmcAssociator:
    """Streaming 3-Tier LPR + Visual Re-ID + Attribute + ST Graph MTMC Engine."""

    def __init__(
        self,
        topology: SpatioTemporalGraph,
        cfg: MtmcConfig | None = None,
        *,
        logger: StructuredLogger | None = None,
        auto_rerank_interval: int = 0,
        auto_rerank_window_ms: int = 15_000,
    ) -> None:
        self._topo = topology
        self._cfg = cfg or MtmcConfig()
        self._logger = logger or get_logger("mtmc_online")
        self._auto_rerank_interval = max(0, int(auto_rerank_interval))
        self._auto_rerank_window_ms = max(1, int(auto_rerank_window_ms))
        self._batch_seq = 0
        self._gallery = StreamingVectorGallery(dim=512, use_rust=self._cfg.use_rust_gallery)
        self._obs_by_uid: dict[str, TrackletObservation] = {}
        self._uid_to_gid: dict[str, str] = {}
        self._gid_members: dict[str, set[str]] = {}
        self._global_ema: dict[str, np.ndarray] = {}
        self._next_gid_seq = 1
        self._seen_anomalies: dict[tuple[str, str], None] = {}
        self.anomalies: list[PlateAnomalyEvent] = []
        self.retroactive_merges: list[tuple[str, str, str]] = []
        self._pending_store_anomalies: list[PlateAnomalyEvent] = []
        self._pending_removed_gids: list[str] = []

    @property
    def gallery(self) -> StreamingVectorGallery:
        return self._gallery

    def _alloc_gid(self) -> str:
        gid = f"G-{self._next_gid_seq:05d}"
        self._next_gid_seq += 1
        return gid

    def _record_anomaly(
        self,
        plate: str,
        obs_a: TrackletObservation,
        obs_b: TrackletObservation,
        reason: str,
        sim: float,
    ) -> None:
        dedup_key = (plate, obs_b.uid)
        if dedup_key in self._seen_anomalies:
            return
        self._seen_anomalies[dedup_key] = None
        aid = f"ANOM-{uuid.uuid4().hex[:12]}"
        ev = PlateAnomalyEvent(
            anomaly_id=aid,
            plate_text=plate,
            cam_a=obs_a.camera_id,
            track_a=int(obs_a.track_id),
            cam_b=obs_b.camera_id,
            track_b=int(obs_b.track_id),
            ts_a_ms=int(obs_a.t_end_ms),
            ts_b_ms=int(obs_b.t_start_ms),
            reason=reason,
            visual_sim=round(float(np.clip(sim, -1.0, 1.0)), 4),
        )
        self.anomalies.append(ev)
        self._pending_store_anomalies.append(ev)

    def _check_st(self, a: TrackletObservation, b: TrackletObservation) -> StCheckResult:
        wa, wb = _sync_world_pair(a, b)
        return self._topo.check_pair(
            cam_a=a.camera_id,
            t_start_a=a.t_start_ms,
            t_end_a=a.t_end_ms,
            class_a=a.class_name,
            world_xy_a=wa,
            exit_zone_a=a.exit_zone_id,
            entry_zone_a=a.entry_zone_id,
            cam_b=b.camera_id,
            t_start_b=b.t_start_ms,
            t_end_b=b.t_end_ms,
            class_b=b.class_name,
            world_xy_b=wb,
            exit_zone_b=b.exit_zone_id,
            entry_zone_b=b.entry_zone_id,
            is_occluded=min(a.part_vis[0], a.part_vis[1], b.part_vis[0], b.part_vis[1]) < 0.45,
        )

    def _has_same_cam_overlap(self, gid: str, obs: TrackletObservation) -> bool:
        """Return True if gid already owns a temporally overlapping tracklet in obs.camera_id."""
        for member_uid in self._gid_members.get(gid, ()):
            if member_uid == obs.uid:
                continue
            member = self._obs_by_uid.get(member_uid)
            if (
                member is not None
                and member.camera_id == obs.camera_id
                and min(member.t_end_ms, obs.t_end_ms) >= max(member.t_start_ms, obs.t_start_ms)
            ):
                return True
        return False

    def _merge_global_ids(self, loser_gid: str, keeper_gid: str, reason: str) -> bool:
        if loser_gid == keeper_gid:
            return True
        loser_members = self._gid_members.get(loser_gid, set())
        for uid in loser_members:
            member = self._obs_by_uid.get(uid)
            if member is not None and self._has_same_cam_overlap(keeper_gid, member):
                return False
        self._gallery.update_global_id(loser_gid, keeper_gid)
        for uid in loser_members:
            if self._uid_to_gid.get(uid) == loser_gid:
                self._uid_to_gid[uid] = keeper_gid
        moved = self._gid_members.pop(loser_gid, set())
        self._gid_members.setdefault(keeper_gid, set()).update(moved)
        self._global_ema.pop(loser_gid, None)
        self.retroactive_merges.append((loser_gid, keeper_gid, reason))
        self._pending_removed_gids.append(loser_gid)
        return True

    def _update_qe_prototype(self, gid: str, obs: TrackletObservation) -> None:
        if obs.quality < self._cfg.qe_min_quality or min(obs.part_vis) < 0.60:
            if gid not in self._global_ema:
                self._global_ema[gid] = _norm_vec(obs.emb)
            return
        alpha = 1.0 / (1.0 + math.exp(-float(self._cfg.alpha_qe) * (obs.quality - 0.5)))
        prev = self._global_ema.get(gid)
        if prev is None:
            self._global_ema[gid] = _norm_vec(obs.emb)
        else:
            blended = (1.0 - 0.35 * alpha) * prev + (0.35 * alpha) * _norm_vec(obs.emb)
            self._global_ema[gid] = _norm_vec(blended)

    def _evaluate_candidate(
        self,
        obs: TrackletObservation,
        cand_obs: TrackletObservation,
        *,
        norm_plate_in: str | None,
        is_confirmed_in: bool,
        cand_gid: str | None = None,
    ) -> tuple[str, float, float, float] | None:
        """Evaluate candidate pair returning `(tier, cost, visual_sim, st_penalty)` or `None`."""
        cls_pen = class_compatibility_penalty(obs.class_name, cand_obs.class_name)
        st = self._check_st(obs, cand_obs)
        sim = _obs_pair_sim(obs, cand_obs.emb, cand_obs.alt_emb, cand_obs.part_vis)
        if cand_gid is not None and cand_gid in self._global_ema:
            ema_vec = self._global_ema[cand_gid]
            sim_ema = part_aware_cosine_sim(
                obs.emb,
                ema_vec,
                part_vis_q=obs.part_vis,
                part_vis_p=(1.0, 1.0),
            )
            if obs.alt_emb is not None:
                sim_ema = max(
                    sim_ema,
                    part_aware_cosine_sim(
                        obs.alt_emb,
                        ema_vec,
                        part_vis_q=obs.part_vis,
                        part_vis_p=(1.0, 1.0),
                    ),
                )
            sim = max(sim, float(sim_ema))

        norm_plate_c = (
            normalize_plate_text(cand_obs.plate_state.plate_text)
            if cand_obs.plate_state is not None and cand_obs.plate_state.plate_text
            else None
        )
        is_confirmed_c = (
            cand_obs.plate_state is not None
            and cand_obs.plate_state.status == "CONFIRMED"
            and norm_plate_c is not None
        )

        # Duplicate-Plate / Contradicting-Plate checks
        if is_confirmed_in and is_confirmed_c and norm_plate_in == norm_plate_c:
            high_conf_votes = (
                obs.plate_state is not None
                and obs.plate_state.valid_votes >= 3
                and obs.plate_state.conf >= 0.90
                and cand_obs.plate_state is not None
                and cand_obs.plate_state.valid_votes >= 3
                and cand_obs.plate_state.conf >= 0.90
            )
            if (
                cls_pen is None
                or (not st.allowed)
                or (sim < self._cfg.clone_vis_ceiling and cls_pen > 0.0)
                or (high_conf_votes and sim < self._cfg.clone_vis_ceiling)
            ):
                if high_conf_votes or not st.allowed or cls_pen is None:
                    self._record_anomaly(
                        str(norm_plate_in),
                        cand_obs,
                        obs,
                        reason=f"clone_or_impossible_st:{st.reason}:cls={cls_pen}",
                        sim=sim,
                    )
                return None
            if sim >= self._cfg.min_plate_vis_sanity:
                cost = 0.05 + 0.15 * st.penalty + 0.5 * cls_pen
                return ("TIER1_PLATE", round(cost, 4), sim, st.penalty)
            return None

        if cls_pen is None or not st.allowed:
            return None

        # Contradicting confirmed plates prevent visual merge unless same plate.
        if is_confirmed_in and is_confirmed_c and norm_plate_in != norm_plate_c:
            d_ocr = vn_ocr_confusion_distance(str(norm_plate_in), str(norm_plate_c))
            if 0.0 < d_ocr <= 1.0 and sim >= 0.55:
                c_fuzzy = (
                    0.45 * (1.0 - sim) + 0.30 * min(1.0, d_ocr / 1.5) + 0.25 * st.penalty + cls_pen
                )
                if c_fuzzy <= self._cfg.tau_fuzzy_ocr:
                    return ("TIER1_5_FUZZY_OCR", round(c_fuzzy, 4), sim, st.penalty)
            return None

        # Tier 1.5 when at least one side is confirmed/pending with readable length >= 5
        if norm_plate_in and norm_plate_c and len(norm_plate_in) >= 5 and len(norm_plate_c) >= 5:
            d_ocr = vn_ocr_confusion_distance(norm_plate_in, norm_plate_c)
            if d_ocr == 0.0 and sim >= 0.45:
                cost = 0.10 + 0.20 * st.penalty + 0.5 * cls_pen
                return ("TIER1_5_FUZZY_OCR", round(cost, 4), sim, st.penalty)
            if 0.0 < d_ocr <= 1.0 and sim >= 0.55:
                c_fuzzy = (
                    0.45 * (1.0 - sim) + 0.30 * min(1.0, d_ocr / 1.5) + 0.25 * st.penalty + cls_pen
                )
                if c_fuzzy <= self._cfg.tau_fuzzy_ocr:
                    return ("TIER1_5_FUZZY_OCR", round(c_fuzzy, 4), sim, st.penalty)

        # Tier 2: Dual-Part Visual Re-ID + Lab Color Attr + ST Graph
        d_attr = (
            bhattacharyya_distance(obs.attr_hist, cand_obs.attr_hist)
            if (obs.attr_hist is not None and cand_obs.attr_hist is not None)
            else 0.35
        )
        c_vis = 0.65 * (1.0 - sim) + 0.10 * d_attr + 0.25 * st.penalty + cls_pen
        if c_vis <= self._cfg.tau_visual:
            return ("TIER2_VISUAL_ST", round(c_vis, 4), sim, st.penalty)
        return None

    def _collect_candidates(self, obs: TrackletObservation) -> list[TrackletObservation]:
        norm_plate_in = (
            normalize_plate_text(obs.plate_state.plate_text)
            if obs.plate_state is not None and obs.plate_state.plate_text
            else None
        )
        cands: dict[str, TrackletObservation] = {}
        if norm_plate_in:
            for hit, _, _ in self._gallery.lookup_by_plate(norm_plate_in):
                if hit.uid != obs.uid and hit.uid in self._obs_by_uid:
                    cands[hit.uid] = self._obs_by_uid[hit.uid]

        # Windowed visual search via Rust SIMD / NumPy gallery (overlap gated downstream)
        win_ms = int(self._cfg.window_sec * 1000.0)
        allowed_classes = _compatible_classes(obs.class_name)
        min_t_ms = max(0, obs.t_start_ms - win_ms)
        max_t_ms = obs.t_end_ms + win_ms
        query_embs = [obs.emb] if obs.alt_emb is None else [obs.emb, obs.alt_emb]
        search_batch_fn = getattr(self._gallery, "search_batch", None)
        if len(query_embs) > 1 and callable(search_batch_fn):
            batches = search_batch_fn(
                query_embs,
                exclude_cam=None,
                allowed_classes=allowed_classes,
                min_t_ms=min_t_ms,
                max_t_ms=max_t_ms,
                top_k=48,
                query_part_vis=obs.part_vis,
                approximate=self._cfg.approximate_gallery_search,
            )
            for batch_hits in batches:
                for hit in batch_hits:
                    if hit.uid != obs.uid and hit.uid in self._obs_by_uid:
                        cands[hit.uid] = self._obs_by_uid[hit.uid]
        else:
            for query_emb in query_embs:
                single_hits: list[GalleryHit] = self._gallery.search(
                    query_emb,
                    exclude_cam=None,
                    allowed_classes=allowed_classes,
                    min_t_ms=min_t_ms,
                    max_t_ms=max_t_ms,
                    top_k=48,
                    query_part_vis=obs.part_vis,
                )
                for hit in single_hits:
                    if hit.uid != obs.uid and hit.uid in self._obs_by_uid:
                        cands[hit.uid] = self._obs_by_uid[hit.uid]
        return list(cands.values())

    def _finalize_link(
        self,
        obs: TrackletObservation,
        *,
        gid: str,
        tier: str,
        cost: float,
        sim: float,
        st_pen: float,
    ) -> GlobalTrackLink:
        norm_plate = (
            normalize_plate_text(obs.plate_state.plate_text)
            if obs.plate_state is not None
            and obs.plate_state.status == "CONFIRMED"
            and obs.plate_state.plate_text
            else None
        )
        cls_norm = normalize_canonical_class_name(obs.class_name)
        prev_gid = self._uid_to_gid.get(obs.uid)
        if prev_gid is not None and prev_gid != gid and prev_gid in self._gid_members:
            self._gid_members[prev_gid].discard(obs.uid)
            if not self._gid_members[prev_gid]:
                self._gid_members.pop(prev_gid, None)
                self._global_ema.pop(prev_gid, None)
        self._obs_by_uid[obs.uid] = obs
        self._uid_to_gid[obs.uid] = gid
        self._gid_members.setdefault(gid, set()).add(obs.uid)
        self._update_qe_prototype(gid, obs)
        self._gallery.upsert(
            obs.uid,
            gid,
            obs.camera_id,
            cls_norm,
            obs.t_start_ms,
            obs.t_end_ms,
            obs.emb,
            alt_emb=obs.alt_emb,
            part_vis=obs.part_vis,
            plate_text=norm_plate,
        )
        return GlobalTrackLink(
            global_id=gid,
            camera_id=obs.camera_id,
            track_id=int(obs.track_id),
            class_name=cls_norm,  # type: ignore[arg-type]
            plate_text=norm_plate,
            match_tier=tier,  # type: ignore[arg-type]
            match_cost=round(max(0.0, float(cost)), 4),
            visual_sim=round(float(np.clip(sim, -1.0, 1.0)), 4),
            st_penalty=round(float(np.clip(st_pen, 0.0, 1.0)), 4),
            first_seen_ms=int(obs.t_start_ms),
            last_seen_ms=int(obs.t_end_ms),
        )

    def associate(self, obs: TrackletObservation) -> GlobalTrackLink:
        """Associate a single tracklet observation across cameras and update streaming gallery."""
        return self.associate_batch([obs])[0]

    def associate_batch(self, observations: Sequence[TrackletObservation]) -> list[GlobalTrackLink]:
        """Batch 1-1 Hungarian cross-camera matching avoiding duplicate collisions."""
        if not observations:
            return []

        per_obs_scores: list[dict[str, tuple[str, float, float, float, str]]] = []
        per_obs_plates: list[tuple[str | None, bool]] = []
        gid_pool_set: set[str] = set()

        win_ms = int(self._cfg.window_sec * 1000.0)
        pre_cands_by_idx: list[list[TrackletObservation]] | None = None
        search_batch_fn = getattr(self._gallery, "search_batch", None)
        if callable(search_batch_fn) and len(observations) > 1:
            per_obs_cand_maps: list[dict[str, TrackletObservation]] = [{} for _ in observations]
            grouped_queries: dict[
                tuple[str, ...], list[tuple[int, np.ndarray, tuple[float, float], int, int]]
            ] = {}
            for obs_idx, obs in enumerate(observations):
                norm_plate_in = (
                    normalize_plate_text(obs.plate_state.plate_text)
                    if obs.plate_state is not None and obs.plate_state.plate_text
                    else None
                )
                if norm_plate_in:
                    for hit, _, _ in self._gallery.lookup_by_plate(norm_plate_in):
                        if hit.uid != obs.uid and hit.uid in self._obs_by_uid:
                            per_obs_cand_maps[obs_idx][hit.uid] = self._obs_by_uid[hit.uid]
                cls_key = tuple(_compatible_classes(obs.class_name))
                obs_min_t = max(0, obs.t_start_ms - win_ms)
                obs_max_t = obs.t_end_ms + win_ms
                grp = grouped_queries.setdefault(cls_key, [])
                grp.append((obs_idx, obs.emb, obs.part_vis, obs_min_t, obs_max_t))
                if obs.alt_emb is not None:
                    grp.append((obs_idx, obs.alt_emb, obs.part_vis, obs_min_t, obs_max_t))

            max_span = max(1, 3 * max(1, win_ms))
            for cls_key, raw_entries in grouped_queries.items():
                sorted_entries = sorted(raw_entries, key=lambda e: e[3])
                chunks: list[list[tuple[int, np.ndarray, tuple[float, float], int, int]]] = []
                cur_chunk: list[tuple[int, np.ndarray, tuple[float, float], int, int]] = []
                chunk_min_t = 0
                for ent in sorted_entries:
                    if not cur_chunk:
                        chunk_min_t = ent[3]
                        cur_chunk.append(ent)
                    elif (ent[4] - chunk_min_t) <= max_span:
                        cur_chunk.append(ent)
                    else:
                        chunks.append(cur_chunk)
                        chunk_min_t = ent[3]
                        cur_chunk = [ent]
                if cur_chunk:
                    chunks.append(cur_chunk)

                for entries in chunks:
                    grp_min_t = min(e[3] for e in entries)
                    grp_max_t = max(e[4] for e in entries)
                    batches = search_batch_fn(
                        [e[1] for e in entries],
                        exclude_cam=None,
                        allowed_classes=list(cls_key),
                        min_t_ms=grp_min_t,
                        max_t_ms=grp_max_t,
                        top_k=48,
                        query_part_vis=[e[2] for e in entries],
                        approximate=self._cfg.approximate_gallery_search,
                    )
                    for (obs_idx, _emb, _pv, obs_min_t, obs_max_t), batch_hits in zip(
                        entries, batches, strict=True
                    ):
                        obs_uid = observations[obs_idx].uid
                        cmap = per_obs_cand_maps[obs_idx]
                        for hit in batch_hits:
                            if hit.uid == obs_uid:
                                continue
                            if hit.t_end_ms < obs_min_t or hit.t_start_ms > obs_max_t:
                                continue
                            cand_obs = self._obs_by_uid.get(hit.uid)
                            if cand_obs is not None:
                                cmap[hit.uid] = cand_obs
            pre_cands_by_idx = [list(m.values()) for m in per_obs_cand_maps]

        for obs_idx, obs in enumerate(observations):
            norm_plate_in = (
                normalize_plate_text(obs.plate_state.plate_text)
                if obs.plate_state is not None and obs.plate_state.plate_text
                else None
            )
            is_conf_in = (
                obs.plate_state is not None
                and obs.plate_state.status == "CONFIRMED"
                and norm_plate_in is not None
            )
            per_obs_plates.append((norm_plate_in, is_conf_in))
            cands = (
                pre_cands_by_idx[obs_idx]
                if pre_cands_by_idx is not None
                else self._collect_candidates(obs)
            )
            best_by_gid: dict[str, tuple[str, float, float, float, str]] = {}
            for cand in cands:
                cgid = self._uid_to_gid.get(cand.uid)
                if cgid is None or self._has_same_cam_overlap(cgid, obs):
                    continue
                ev = self._evaluate_candidate(
                    obs,
                    cand,
                    norm_plate_in=norm_plate_in,
                    is_confirmed_in=is_conf_in,
                    cand_gid=cgid,
                )
                if ev is None:
                    continue
                tier, cost, sim, st_pen = ev
                prev = best_by_gid.get(cgid)
                if prev is None or cost < prev[1]:
                    best_by_gid[cgid] = (tier, cost, sim, st_pen, cgid)
                    gid_pool_set.add(cgid)
            per_obs_scores.append(best_by_gid)

        gid_pool = sorted(gid_pool_set)
        assigned: dict[int, tuple[str, float, float, float, str]] = {}
        if gid_pool:
            n_obs = len(observations)
            n_gid = len(gid_pool)
            cost_mat = np.full((n_obs, n_gid), 1e6, dtype=np.float64)
            gid_to_col = {g: c for c, g in enumerate(gid_pool)}
            for r, gmap in enumerate(per_obs_scores):
                for g, tup in gmap.items():
                    cost_mat[r, gid_to_col[g]] = tup[1]
            rows, cols = linear_sum_assignment(cost_mat)
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                if cost_mat[r, c] < 1e5:
                    assigned[r] = per_obs_scores[r][gid_pool[c]]

        gid_redirect: dict[str, str] = {}

        def _resolve_gid(gid: str) -> str:
            cur = gid
            seen: set[str] = set()
            while cur in gid_redirect and cur not in seen:
                seen.add(cur)
                cur = gid_redirect[cur]
            return cur

        links: list[GlobalTrackLink] = []
        batch_newly_finalized: list[TrackletObservation] = []
        win_ms = int(self._cfg.window_sec * 1000.0)
        for idx, obs in enumerate(observations):
            raw_existing = self._uid_to_gid.get(obs.uid)
            existing_gid = _resolve_gid(raw_existing) if raw_existing is not None else None
            match = assigned.get(idx)
            if match is None and existing_gid is None and batch_newly_finalized:
                norm_plate_in, is_conf_in = per_obs_plates[idx]
                allowed_classes = _compatible_classes(obs.class_name)
                min_t_ms = max(0, obs.t_start_ms - win_ms)
                max_t_ms = obs.t_end_ms + win_ms
                best_intra: tuple[str, float, float, float, str] | None = None
                for cand in batch_newly_finalized:
                    if cand.uid == obs.uid:
                        continue
                    if normalize_canonical_class_name(cand.class_name) not in allowed_classes:
                        continue
                    if cand.t_end_ms < min_t_ms or cand.t_start_ms > max_t_ms:
                        continue
                    cgid = self._uid_to_gid.get(cand.uid)
                    if cgid is None or self._has_same_cam_overlap(cgid, obs):
                        continue
                    ev = self._evaluate_candidate(
                        obs,
                        cand,
                        norm_plate_in=norm_plate_in,
                        is_confirmed_in=is_conf_in,
                        cand_gid=cgid,
                    )
                    if ev is None:
                        continue
                    tier, cost, sim, st_pen = ev
                    if best_intra is None or cost < best_intra[1]:
                        best_intra = (tier, cost, sim, st_pen, cgid)
                match = best_intra

            if match is not None:
                tier, cost, sim, st_pen, raw_target = match
                target_gid = _resolve_gid(raw_target)
                if existing_gid is not None and existing_gid != target_gid:
                    merged = self._merge_global_ids(existing_gid, target_gid, reason=tier)
                    if merged:
                        gid_redirect[existing_gid] = target_gid
                        gid = target_gid
                    else:
                        gid = existing_gid
                        tier, cost, sim, st_pen = ("NEW", 0.0, 1.0, 0.0)
                elif existing_gid is None and self._has_same_cam_overlap(target_gid, obs):
                    gid = self._alloc_gid()
                    tier, cost, sim, st_pen = ("NEW", 0.0, 1.0, 0.0)
                else:
                    gid = target_gid
            else:
                gid = existing_gid if existing_gid is not None else self._alloc_gid()
                tier, cost, sim, st_pen = ("NEW", 0.0, 1.0, 0.0)
            links.append(
                self._finalize_link(obs, gid=gid, tier=tier, cost=cost, sim=sim, st_pen=st_pen)
            )
            batch_newly_finalized.append(obs)
        self._batch_seq += 1
        if self._auto_rerank_interval > 0 and self._batch_seq % self._auto_rerank_interval == 0:
            merged_pairs = self.rerank_recent_window(
                now_ms=max(int(o.t_end_ms) for o in observations),
                window_ms=self._auto_rerank_window_ms,
            )
            if merged_pairs:
                rerank_map = dict(merged_pairs)

                def _resolve_rerank_gid(gid: str) -> str:
                    keeper = gid
                    seen: set[str] = set()
                    while keeper in rerank_map and keeper not in seen:
                        seen.add(keeper)
                        keeper = rerank_map[keeper]
                    return keeper

                links = [
                    lk.model_copy(update={"global_id": _resolve_rerank_gid(lk.global_id)})
                    for lk in links
                ]
        return links

    def rerank_recent_window(
        self,
        now_ms: int,
        window_ms: int = 15_000,
        *,
        min_visual_sim: float | None = None,
        max_cost: float | None = None,
        jaccard_threshold: float = 0.45,
    ) -> list[tuple[str, str]]:
        """Re-rank recent global IDs and merge fragmented tracks with compatible appearance & ST."""
        cutoff_ms = int(now_ms) - max(0, int(window_ms))
        recent_records: list[tuple[int, str, list[TrackletObservation]]] = []
        for gid, uids in self._gid_members.items():
            members = [self._obs_by_uid[u] for u in uids if u in self._obs_by_uid]
            if not members:
                continue
            if max(m.t_end_ms for m in members) >= cutoff_ms:
                recent_records.append((min(m.t_start_ms for m in members), gid, members))

        n = len(recent_records)
        if n < 2:
            return []
        recent_records.sort(key=lambda item: (item[0], item[1]))

        gids = [rec[1] for rec in recent_records]
        members_list = [rec[2] for rec in recent_records]
        sim_mat = np.eye(n, dtype=np.float64)
        cannot_link = np.zeros((n, n), dtype=bool)
        pair_info: dict[tuple[int, int], tuple[float, float, bool]] = {}
        hard_st_blocks = {
            "same_camera_overlap",
            "overlap_world_dist_exceeded",
            "impossible_simultaneous_transit",
            "transition_window_miss",
            "zone_transit_window_miss",
        }

        for i in range(n):
            gid_i = gids[i]
            mems_i = members_list[i]
            for j in range(i + 1, n):
                gid_j = gids[j]
                mems_j = members_list[j]
                blocked = False
                any_st_allowed = False
                any_confirmed_plate = False
                best_sim = -1.0
                best_cost = 1e6

                for mi in mems_i:
                    pi = (
                        normalize_plate_text(mi.plate_state.plate_text)
                        if mi.plate_state is not None and mi.plate_state.plate_text
                        else None
                    )
                    ci_conf = bool(
                        mi.plate_state is not None
                        and mi.plate_state.status == "CONFIRMED"
                        and pi is not None
                    )
                    for mj in mems_j:
                        if mi.camera_id == mj.camera_id and min(mi.t_end_ms, mj.t_end_ms) >= max(
                            mi.t_start_ms, mj.t_start_ms
                        ):
                            blocked = True
                            break
                        cls_pen = class_compatibility_penalty(mi.class_name, mj.class_name)
                        if cls_pen is None:
                            blocked = True
                            break

                        pj = (
                            normalize_plate_text(mj.plate_state.plate_text)
                            if mj.plate_state is not None and mj.plate_state.plate_text
                            else None
                        )
                        cj_conf = bool(
                            mj.plate_state is not None
                            and mj.plate_state.status == "CONFIRMED"
                            and pj is not None
                        )
                        pair_sim = _obs_pair_sim(mi, mj.emb, mj.alt_emb, mj.part_vis)
                        for ema_gid, q_obs in ((gid_i, mj), (gid_j, mi)):
                            if ema_gid in self._global_ema:
                                ema_vec = self._global_ema[ema_gid]
                                pair_sim = max(
                                    pair_sim,
                                    part_aware_cosine_sim(
                                        q_obs.emb,
                                        ema_vec,
                                        part_vis_q=q_obs.part_vis,
                                        part_vis_p=(1.0, 1.0),
                                    ),
                                )
                                if q_obs.alt_emb is not None:
                                    pair_sim = max(
                                        pair_sim,
                                        part_aware_cosine_sim(
                                            q_obs.alt_emb,
                                            ema_vec,
                                            part_vis_q=q_obs.part_vis,
                                            part_vis_p=(1.0, 1.0),
                                        ),
                                    )

                        if ci_conf and cj_conf and pi != pj:
                            d_ocr = vn_ocr_confusion_distance(str(pi), str(pj))
                            if not (0.0 < d_ocr <= 1.0 and pair_sim >= 0.55):
                                blocked = True
                                break

                        st = self._check_st(mi, mj)
                        if not st.allowed:
                            if st.reason in hard_st_blocks:
                                blocked = True
                                break
                            continue

                        any_st_allowed = True
                        best_sim = max(best_sim, pair_sim)
                        d_attr = (
                            bhattacharyya_distance(mi.attr_hist, mj.attr_hist)
                            if (mi.attr_hist is not None and mj.attr_hist is not None)
                            else 0.35
                        )
                        c_vis = (
                            0.65 * (1.0 - pair_sim) + 0.10 * d_attr + 0.25 * st.penalty + cls_pen
                        )
                        best_cost = min(best_cost, c_vis)
                        if (
                            ci_conf
                            and cj_conf
                            and pi == pj
                            and pair_sim >= self._cfg.min_plate_vis_sanity
                        ):
                            any_confirmed_plate = True
                            c_plate = 0.05 + 0.15 * st.penalty + 0.5 * cls_pen
                            best_cost = min(best_cost, c_plate)
                    if blocked:
                        break

                if blocked or not any_st_allowed:
                    cannot_link[i, j] = cannot_link[j, i] = True
                    sim_mat[i, j] = sim_mat[j, i] = -1.0
                else:
                    sim_mat[i, j] = sim_mat[j, i] = best_sim
                    pair_info[(i, j)] = (best_cost, best_sim, any_confirmed_plate)

        jaccard_dist = (
            _compute_masked_jaccard(
                sim_mat,
                cannot_link,
                k1=min(self._cfg.offline_k1, n),
                k2=min(self._cfg.offline_k2, n),
                lambda_val=self._cfg.offline_lambda,
            )
            if n >= 3
            else None
        )

        eff_min_sim = 0.78 if min_visual_sim is None else float(min_visual_sim)
        eff_max_cost = max(self._cfg.tau_visual, 0.24) if max_cost is None else float(max_cost)
        candidates: list[tuple[float, int, int]] = []
        for (i, j), (best_cost, best_sim, same_plate) in pair_info.items():
            passes_jaccard = (
                jaccard_dist is not None
                and best_sim >= eff_min_sim
                and float(jaccard_dist[i, j]) <= jaccard_threshold
            )
            if (
                same_plate
                or (best_sim >= eff_min_sim and best_cost <= eff_max_cost)
                or passes_jaccard
            ):
                candidates.append((best_cost, i, j))
        candidates.sort()

        redirect: dict[str, str] = {}
        gid_to_indices: dict[str, set[int]] = {gids[idx]: {idx} for idx in range(n)}

        def _resolve(gid: str) -> str:
            cur = gid
            seen: set[str] = set()
            while cur in redirect and cur not in seen:
                seen.add(cur)
                cur = redirect[cur]
            return cur

        def _can_merge_gids(keeper_gid: str, loser_gid: str) -> bool:
            k_indices = gid_to_indices.get(keeper_gid, ())
            l_indices = gid_to_indices.get(loser_gid, ())
            if any(bool(cannot_link[ia, ib]) for ia in k_indices for ib in l_indices):
                return False

            k_mems = [
                self._obs_by_uid[u]
                for u in self._gid_members.get(keeper_gid, ())
                if u in self._obs_by_uid
            ]
            l_mems = [
                self._obs_by_uid[u]
                for u in self._gid_members.get(loser_gid, ())
                if u in self._obs_by_uid
            ]
            any_st_allowed = not (k_mems and l_mems)
            for mk in k_mems:
                pk = (
                    normalize_plate_text(mk.plate_state.plate_text)
                    if mk.plate_state is not None and mk.plate_state.plate_text
                    else None
                )
                ck = bool(
                    mk.plate_state is not None
                    and mk.plate_state.status == "CONFIRMED"
                    and pk is not None
                )
                for ml in l_mems:
                    if mk.camera_id == ml.camera_id and min(mk.t_end_ms, ml.t_end_ms) >= max(
                        mk.t_start_ms, ml.t_start_ms
                    ):
                        return False
                    if class_compatibility_penalty(mk.class_name, ml.class_name) is None:
                        return False
                    pl = (
                        normalize_plate_text(ml.plate_state.plate_text)
                        if ml.plate_state is not None and ml.plate_state.plate_text
                        else None
                    )
                    cl = bool(
                        ml.plate_state is not None
                        and ml.plate_state.status == "CONFIRMED"
                        and pl is not None
                    )
                    if ck and cl and pk != pl:
                        sim_kl = _obs_pair_sim(mk, ml.emb, ml.alt_emb, ml.part_vis)
                        d_ocr = vn_ocr_confusion_distance(str(pk), str(pl))
                        if not (0.0 < d_ocr <= 1.0 and sim_kl >= 0.55):
                            return False
                    st = self._check_st(mk, ml)
                    if not st.allowed:
                        if st.reason in hard_st_blocks:
                            return False
                    else:
                        any_st_allowed = True
            return any_st_allowed

        merged_pairs: list[tuple[str, str]] = []
        for _, i, j in candidates:
            keeper = _resolve(gids[i])
            loser = _resolve(gids[j])
            if keeper == loser or not _can_merge_gids(keeper, loser):
                continue
            if self._merge_global_ids(loser, keeper, reason="RERANK_WINDOW"):
                redirect[loser] = keeper
                gid_to_indices.setdefault(keeper, set()).update(gid_to_indices.pop(loser, set()))
                merged_pairs.append((loser, keeper))
        return merged_pairs

    def pop_unpersisted_anomalies(self) -> list[PlateAnomalyEvent]:
        """Drain newly recorded anomalies not yet written to SQLite."""
        out = list(self._pending_store_anomalies)
        self._pending_store_anomalies.clear()
        return out

    def pop_unpersisted_removed_gids(self) -> list[str]:
        """Drain merged loser global_ids not yet pruned from SQLite `global_tracks`."""
        out = list(self._pending_removed_gids)
        self._pending_removed_gids.clear()
        return out

    def evict_expired(self, current_ms: int) -> int:
        cutoff = int(current_ms) - int(round(self._cfg.window_sec * 1000.0))
        if cutoff <= 0:
            return 0
        removed = self._gallery.evict_older_than(cutoff)
        stale_uids = [u for u, o in self._obs_by_uid.items() if o.t_end_ms < cutoff]
        for u in stale_uids:
            self._obs_by_uid.pop(u, None)
            gid = self._uid_to_gid.pop(u, None)
            if gid is not None and gid in self._gid_members:
                self._gid_members[gid].discard(u)
                if not self._gid_members[gid]:
                    self._gid_members.pop(gid, None)
                    self._global_ema.pop(gid, None)
        max_hist = 2000
        if len(self.anomalies) > max_hist:
            del self.anomalies[:-max_hist]
        if len(self.retroactive_merges) > max_hist:
            del self.retroactive_merges[:-max_hist]
        if len(self._pending_store_anomalies) > max_hist:
            del self._pending_store_anomalies[:-max_hist]
        if len(self._pending_removed_gids) > max_hist:
            del self._pending_removed_gids[:-max_hist]
        while len(self._seen_anomalies) > max_hist * 2:
            self._seen_anomalies.pop(next(iter(self._seen_anomalies)))
        return removed


def _compute_masked_jaccard(
    sim_mat: np.ndarray,
    cannot_link: np.ndarray,
    *,
    k1: int = 20,
    k2: int = 6,
    lambda_val: float = 0.30,
) -> np.ndarray:
    """Compute k-Reciprocal Re-ranking blended distance respecting hard cannot_link constraints."""
    n = int(sim_mat.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)

    orig_dist = np.clip(1.0 - sim_mat.astype(np.float64), 0.0, 2.0)
    orig_dist = np.where(cannot_link, 10.0, orig_dist)
    np.fill_diagonal(orig_dist, 0.0)

    k1_eff = min(max(1, k1), n)
    order = np.argsort(orig_dist, axis=1, kind="mergesort")
    k_recip_list: list[np.ndarray] = []
    for i in range(n):
        fwd = set(order[i, : k1_eff + 1].tolist())
        recip = {
            c for c in fwd if i in set(order[c, : k1_eff + 1].tolist()) and not cannot_link[i, c]
        }
        recip.add(i)
        expanded = set(recip)
        for c in recip:
            half = max(1, round(k1_eff / 2))
            cfwd = set(order[c, : half + 1].tolist())
            crec = {
                q for q in cfwd if c in set(order[q, : half + 1].tolist()) and not cannot_link[c, q]
            }
            if len(crec & recip) >= (2.0 / 3.0) * len(crec):
                expanded.update(crec)
        k_recip_list.append(np.array(sorted(expanded), dtype=np.int64))

    v = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        idx = k_recip_list[i]
        weights = np.exp(-orig_dist[i, idx])
        v[i, idx] = weights / max(1e-12, float(np.sum(weights)))

    k2_eff = min(max(1, k2), n)
    if k2_eff > 1:
        v_qe = np.zeros_like(v)
        for i in range(n):
            nbrs = [int(c) for c in order[i, :k2_eff] if not cannot_link[i, int(c)]]
            v_qe[i] = np.mean(v[nbrs], axis=0) if nbrs else v[i]
        v = v_qe

    # Sparse/row-blocked Jaccard distance D_J(i, j) = 1 - sum(min(V_i, V_j)) / sum(max(V_i, V_j))
    # Since V >= 0, sum(max(V_i, V_j)) = sum(V_i) + sum(V_j) - sum(min(V_i, V_j)), avoiding O(N^3).
    row_sums = v.sum(axis=1)
    min_sum = np.zeros((n, n), dtype=np.float64)
    col_block = 256
    for i in range(n):
        cols_i = np.flatnonzero(v[i] > 0.0)
        if cols_i.size == 0:
            continue
        vi_nz = v[i, cols_i]
        acc = np.zeros(n - i, dtype=np.float64)
        for start in range(0, cols_i.size, col_block):
            c_blk = cols_i[start : start + col_block]
            v_blk = vi_nz[start : start + col_block]
            acc += np.minimum(v[i:, c_blk], v_blk[None, :]).sum(axis=1)
        min_sum[i, i:] = acc
        min_sum[i:, i] = acc
    max_sum = row_sums[:, None] + row_sums[None, :] - min_sum
    jaccard = 1.0 - (min_sum / np.maximum(1e-12, max_sum))

    norm_orig = orig_dist / max(1e-6, float(np.max(np.where(cannot_link, 0.0, orig_dist))) or 1.0)
    blended = (1.0 - lambda_val) * jaccard + lambda_val * np.clip(norm_orig, 0.0, 1.0)
    blended = 0.5 * (blended + blended.T)
    blended = np.where(cannot_link, 1.0, blended)
    np.fill_diagonal(blended, 0.0)
    return np.clip(blended, 0.0, 1.0)


class OfflineMtmcAssociator:
    """Offline Masked k-Reciprocal Re-ranking + Complete-Linkage HAC with LPR & ST constraints."""

    def __init__(self, topology: SpatioTemporalGraph, cfg: MtmcConfig | None = None) -> None:
        self._topo = topology
        self._cfg = cfg or MtmcConfig()

    def cluster(
        self,
        observations: Sequence[TrackletObservation],
        *,
        dist_threshold: float = 0.52,
    ) -> list[GlobalTrackLink]:
        n = len(observations)
        if n == 0:
            return []
        if n == 1:
            o = observations[0]
            cls_norm = normalize_canonical_class_name(o.class_name)
            pl = (
                normalize_plate_text(o.plate_state.plate_text)
                if o.plate_state
                and o.plate_state.status == "CONFIRMED"
                and o.plate_state.plate_text
                else None
            )
            return [
                GlobalTrackLink(
                    global_id="G-00001",
                    camera_id=o.camera_id,
                    track_id=int(o.track_id),
                    class_name=cls_norm,  # type: ignore[arg-type]
                    plate_text=pl,
                    match_tier="NEW",
                    match_cost=0.0,
                    visual_sim=1.0,
                    st_penalty=0.0,
                    first_seen_ms=o.t_start_ms,
                    last_seen_ms=o.t_end_ms,
                )
            ]

        sim_mat = np.eye(n, dtype=np.float64)
        cannot_link = np.zeros((n, n), dtype=bool)

        for i in range(n):
            oi = observations[i]
            pi = (
                normalize_plate_text(oi.plate_state.plate_text)
                if oi.plate_state and oi.plate_state.plate_text
                else None
            )
            ci_conf = bool(oi.plate_state and oi.plate_state.status == "CONFIRMED" and pi)
            for j in range(i + 1, n):
                oj = observations[j]
                cls_pen = class_compatibility_penalty(oi.class_name, oj.class_name)
                wi, wj = _sync_world_pair(oi, oj)
                st = self._topo.check_pair(
                    cam_a=oi.camera_id,
                    t_start_a=oi.t_start_ms,
                    t_end_a=oi.t_end_ms,
                    class_a=oi.class_name,
                    world_xy_a=wi,
                    exit_zone_a=oi.exit_zone_id,
                    entry_zone_a=oi.entry_zone_id,
                    cam_b=oj.camera_id,
                    t_start_b=oj.t_start_ms,
                    t_end_b=oj.t_end_ms,
                    class_b=oj.class_name,
                    world_xy_b=wj,
                    exit_zone_b=oj.exit_zone_id,
                    entry_zone_b=oj.entry_zone_id,
                )
                sim = _obs_pair_sim(oi, oj.emb, oj.alt_emb, oj.part_vis)
                if cls_pen is None or not st.allowed:
                    cannot_link[i, j] = cannot_link[j, i] = True
                    sim_mat[i, j] = sim_mat[j, i] = -1.0
                    continue

                pj = (
                    normalize_plate_text(oj.plate_state.plate_text)
                    if oj.plate_state and oj.plate_state.plate_text
                    else None
                )
                cj_conf = bool(oj.plate_state and oj.plate_state.status == "CONFIRMED" and pj)
                if ci_conf and cj_conf:
                    if pi == pj and sim >= self._cfg.min_plate_vis_sanity:
                        sim = min(1.0, max(sim, 0.96 - 0.1 * st.penalty))
                    elif pi == pj:
                        cannot_link[i, j] = cannot_link[j, i] = True
                        sim = -1.0
                    elif pi != pj:
                        d_ocr = vn_ocr_confusion_distance(str(pi), str(pj))
                        if not (0.0 < d_ocr <= 1.0 and sim >= 0.55):
                            cannot_link[i, j] = cannot_link[j, i] = True
                            sim = -1.0
                else:
                    sim = float(np.clip(sim - 0.25 * st.penalty - cls_pen, -1.0, 1.0))

                sim_mat[i, j] = sim_mat[j, i] = sim

        dist = _compute_masked_jaccard(
            sim_mat,
            cannot_link,
            k1=self._cfg.offline_k1,
            k2=self._cfg.offline_k2,
            lambda_val=self._cfg.offline_lambda,
        )
        condensed = squareform(dist, checks=False)
        z_mat = linkage(condensed, method="complete")
        labels = fcluster(z_mat, t=float(dist_threshold), criterion="distance")

        links: list[GlobalTrackLink] = []
        for idx, o in enumerate(observations):
            cid = int(labels[idx])
            cls_norm = normalize_canonical_class_name(o.class_name)
            pl = (
                normalize_plate_text(o.plate_state.plate_text)
                if o.plate_state
                and o.plate_state.status == "CONFIRMED"
                and o.plate_state.plate_text
                else None
            )
            links.append(
                GlobalTrackLink(
                    global_id=f"G-{cid:05d}",
                    camera_id=o.camera_id,
                    track_id=int(o.track_id),
                    class_name=cls_norm,  # type: ignore[arg-type]
                    plate_text=pl,
                    match_tier="TIER1_PLATE" if pl else "TIER2_VISUAL_ST",
                    match_cost=0.0,
                    visual_sim=1.0,
                    st_penalty=0.0,
                    first_seen_ms=int(o.t_start_ms),
                    last_seen_ms=int(o.t_end_ms),
                )
            )
        return links
