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


def _sync_world_pair(
    a: TrackletObservation,
    b: TrackletObservation,
    *,
    max_dt_ms: int = 600,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Select synchronized world `(xy_a, xy_b)` pair when timestamped samples exist."""
    if a.world_samples and b.world_samples:
        best_dt: int | None = None
        best_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
        for ta, wa in a.world_samples:
            for tb, wb in b.world_samples:
                dt = abs(ta - tb)
                if best_dt is None or dt < best_dt:
                    best_dt = dt
                    best_pair = (wa, wb)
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
    ) -> None:
        self._topo = topology
        self._cfg = cfg or MtmcConfig()
        self._logger = logger or get_logger("mtmc_online")
        self._gallery = StreamingVectorGallery(dim=512, use_rust=self._cfg.use_rust_gallery)
        self._obs_by_uid: dict[str, TrackletObservation] = {}
        self._uid_to_gid: dict[str, str] = {}
        self._gid_members: dict[str, set[str]] = {}
        self._global_ema: dict[str, np.ndarray] = {}
        self._next_gid_seq = 1
        self._seen_anomalies: set[tuple[str, str]] = set()
        self.anomalies: list[PlateAnomalyEvent] = []
        self.retroactive_merges: list[tuple[str, str, str]] = []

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
        self._seen_anomalies.add(dedup_key)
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
        for uid, gid in list(self._uid_to_gid.items()):
            if gid == loser_gid:
                self._uid_to_gid[uid] = keeper_gid
        moved = self._gid_members.pop(loser_gid, set())
        self._gid_members.setdefault(keeper_gid, set()).update(moved)
        self._global_ema.pop(loser_gid, None)
        self.retroactive_merges.append((loser_gid, keeper_gid, reason))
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
            sim_ema = part_aware_cosine_sim(
                obs.emb,
                self._global_ema[cand_gid],
                part_vis_q=obs.part_vis,
                part_vis_p=(1.0, 1.0),
            )
            sim = 0.5 * sim + 0.5 * float(sim_ema)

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
                if (
                    hit.uid != obs.uid
                    and hit.camera_id != obs.camera_id
                    and hit.uid in self._obs_by_uid
                ):
                    cands[hit.uid] = self._obs_by_uid[hit.uid]

        # Windowed visual search via Rust SIMD / NumPy gallery
        win_ms = int(self._cfg.window_sec * 1000.0)
        hits: list[GalleryHit] = self._gallery.search(
            obs.emb,
            exclude_cam=obs.camera_id,
            allowed_classes=_compatible_classes(obs.class_name),
            min_t_ms=max(0, obs.t_start_ms - win_ms),
            max_t_ms=obs.t_end_ms + win_ms,
            top_k=24,
            query_part_vis=obs.part_vis,
        )
        for hit in hits:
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
        gid_pool_set: set[str] = set()

        for obs in observations:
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
            cands = self._collect_candidates(obs)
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
        for idx, obs in enumerate(observations):
            raw_existing = self._uid_to_gid.get(obs.uid)
            existing_gid = _resolve_gid(raw_existing) if raw_existing is not None else None
            match = assigned.get(idx)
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
        return links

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
