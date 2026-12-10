"""Streaming cross-camera vector gallery with Rust SIMD acceleration & NumPy fallback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from traffic_vn.reid.pooling import part_aware_cosine_sim

_RUST_GALLERY_CLS: Any | None = None
try:
    from traffic_vn_tracker_rs import PyRustVectorGallery as _ImportedRustGallery

    _RUST_GALLERY_CLS = _ImportedRustGallery
except Exception:  # pragma: no cover - optional compiled extension fallback
    _RUST_GALLERY_CLS = None


@dataclass(frozen=True, slots=True)
class GalleryHit:
    """Single cross-camera vector gallery search match."""

    uid: str
    global_id: str
    camera_id: str
    class_name: str
    t_start_ms: int
    t_end_ms: int
    plate_text: str | None
    sim: float
    part_vis: tuple[float, float]


@dataclass(slots=True)
class _PyEntry:
    uid: str
    global_id: str
    camera_id: str
    class_name: str
    t_start_ms: int
    t_end_ms: int
    emb: np.ndarray
    alt_emb: np.ndarray | None
    part_vis: tuple[float, float]
    plate_text: str | None


def _l2_f32(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if n > 1e-12 else arr.astype(np.float32)


class PythonVectorGallery:
    """Exact-parity pure-NumPy streaming gallery with O(1) plate index and TTL eviction."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = int(dim)
        self._entries: dict[str, _PyEntry] = {}
        self._plate_index: dict[str, set[str]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._plate_index.clear()

    def upsert(
        self,
        uid: str,
        global_id: str,
        camera_id: str,
        class_name: str,
        t_start_ms: int,
        t_end_ms: int,
        emb: np.ndarray,
        *,
        alt_emb: np.ndarray | None = None,
        part_vis: tuple[float, float] = (1.0, 1.0),
        plate_text: str | None = None,
    ) -> None:
        norm_emb = _l2_f32(emb)
        if norm_emb.size != self.dim:
            raise ValueError(f"emb len {norm_emb.size} != dim {self.dim}")
        norm_alt = _l2_f32(alt_emb) if alt_emb is not None else None
        if norm_alt is not None and norm_alt.size != self.dim:
            raise ValueError(f"alt_emb len {norm_alt.size} != dim {self.dim}")

        prev = self._entries.get(uid)
        if prev is not None and prev.plate_text and prev.plate_text != plate_text:
            bucket = self._plate_index.get(prev.plate_text)
            if bucket is not None:
                bucket.discard(uid)
                if not bucket:
                    self._plate_index.pop(prev.plate_text, None)
        if plate_text:
            self._plate_index.setdefault(plate_text, set()).add(uid)

        self._entries[uid] = _PyEntry(
            uid=uid,
            global_id=global_id,
            camera_id=camera_id,
            class_name=class_name,
            t_start_ms=int(t_start_ms),
            t_end_ms=int(t_end_ms),
            emb=norm_emb,
            alt_emb=norm_alt,
            part_vis=(float(part_vis[0]), float(part_vis[1])),
            plate_text=plate_text,
        )

    def update_global_id(self, old_gid: str, new_gid: str) -> int:
        cnt = 0
        for e in self._entries.values():
            if e.global_id == old_gid:
                e.global_id = new_gid
                cnt += 1
        return cnt

    def evict_older_than(self, cutoff_ms: int) -> int:
        stale = [uid for uid, e in self._entries.items() if e.t_end_ms < cutoff_ms]
        for uid in stale:
            e = self._entries.pop(uid)
            if e.plate_text and e.plate_text in self._plate_index:
                self._plate_index[e.plate_text].discard(uid)
                if not self._plate_index[e.plate_text]:
                    self._plate_index.pop(e.plate_text, None)
        return len(stale)

    def lookup_by_plate(
        self, plate_text: str
    ) -> list[tuple[GalleryHit, np.ndarray, np.ndarray | None]]:
        uids = sorted(self._plate_index.get(plate_text, ()))
        out: list[tuple[GalleryHit, np.ndarray, np.ndarray | None]] = []
        for uid in uids:
            e = self._entries[uid]
            out.append(
                (
                    GalleryHit(
                        uid=e.uid,
                        global_id=e.global_id,
                        camera_id=e.camera_id,
                        class_name=e.class_name,
                        t_start_ms=e.t_start_ms,
                        t_end_ms=e.t_end_ms,
                        plate_text=e.plate_text,
                        sim=1.0,
                        part_vis=e.part_vis,
                    ),
                    e.emb,
                    e.alt_emb,
                )
            )
        return out

    def search(
        self,
        query_emb: np.ndarray,
        *,
        exclude_cam: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        top_k: int = 10,
        query_part_vis: tuple[float, float] = (1.0, 1.0),
    ) -> list[GalleryHit]:
        if top_k <= 0 or not self._entries:
            return []
        q = _l2_f32(query_emb)
        cls_set = set(allowed_classes) if allowed_classes is not None else None
        hits: list[GalleryHit] = []
        for e in self._entries.values():
            if exclude_cam is not None and e.camera_id == exclude_cam:
                continue
            if cls_set is not None and e.class_name not in cls_set:
                continue
            if min_t_ms is not None and e.t_end_ms < min_t_ms:
                continue
            if max_t_ms is not None and e.t_start_ms > max_t_ms:
                continue
            sim = part_aware_cosine_sim(q, e.emb, part_vis_q=query_part_vis, part_vis_p=e.part_vis)
            if e.alt_emb is not None:
                alt_sim = part_aware_cosine_sim(
                    q, e.alt_emb, part_vis_q=query_part_vis, part_vis_p=e.part_vis
                )
                sim = max(sim, alt_sim)
            hits.append(
                GalleryHit(
                    uid=e.uid,
                    global_id=e.global_id,
                    camera_id=e.camera_id,
                    class_name=e.class_name,
                    t_start_ms=e.t_start_ms,
                    t_end_ms=e.t_end_ms,
                    plate_text=e.plate_text,
                    sim=float(sim),
                    part_vis=e.part_vis,
                )
            )
        hits.sort(key=lambda h: (-h.sim, h.uid))
        return hits[:top_k]


class StreamingVectorGallery:
    """Unified streaming MTMC gallery delegating to Rust SIMD core when enabled."""

    def __init__(self, dim: int = 512, *, use_rust: bool = True) -> None:
        self.dim = int(dim)
        self._rust_core: Any | None = (
            _RUST_GALLERY_CLS(self.dim) if (use_rust and _RUST_GALLERY_CLS is not None) else None
        )
        self._py_core = None if self._rust_core is not None else PythonVectorGallery(self.dim)

    @property
    def uses_rust(self) -> bool:
        return self._rust_core is not None

    def __len__(self) -> int:
        if self._rust_core is not None:
            return int(len(self._rust_core))
        assert self._py_core is not None
        return len(self._py_core)

    def clear(self) -> None:
        if self._rust_core is not None:
            self._rust_core.clear()
        else:
            assert self._py_core is not None
            self._py_core.clear()

    def upsert(
        self,
        uid: str,
        global_id: str,
        camera_id: str,
        class_name: str,
        t_start_ms: int,
        t_end_ms: int,
        emb: np.ndarray,
        *,
        alt_emb: np.ndarray | None = None,
        part_vis: tuple[float, float] = (1.0, 1.0),
        plate_text: str | None = None,
    ) -> None:
        if self._rust_core is not None:
            self._rust_core.upsert(
                uid,
                global_id,
                camera_id,
                class_name,
                int(t_start_ms),
                int(t_end_ms),
                np.asarray(emb, dtype=np.float32).tolist(),
                alt_emb=np.asarray(alt_emb, dtype=np.float32).tolist()
                if alt_emb is not None
                else None,
                part_vis=(float(part_vis[0]), float(part_vis[1])),
                plate_text=plate_text,
            )
            return
        assert self._py_core is not None
        self._py_core.upsert(
            uid,
            global_id,
            camera_id,
            class_name,
            t_start_ms,
            t_end_ms,
            emb,
            alt_emb=alt_emb,
            part_vis=part_vis,
            plate_text=plate_text,
        )

    def update_global_id(self, old_gid: str, new_gid: str) -> int:
        if self._rust_core is not None:
            return int(self._rust_core.update_global_id(old_gid, new_gid))
        assert self._py_core is not None
        return self._py_core.update_global_id(old_gid, new_gid)

    def evict_older_than(self, cutoff_ms: int) -> int:
        if self._rust_core is not None:
            return int(self._rust_core.evict_older_than(int(cutoff_ms)))
        assert self._py_core is not None
        return self._py_core.evict_older_than(cutoff_ms)

    def lookup_by_plate(
        self, plate_text: str
    ) -> list[tuple[GalleryHit, np.ndarray, np.ndarray | None]]:
        if self._rust_core is not None:
            rows = self._rust_core.lookup_by_plate(plate_text)
            out: list[tuple[GalleryHit, np.ndarray, np.ndarray | None]] = []
            for uid, gid, cam, cls_name, t0, t1, emb_l, alt_l, pv in rows:
                out.append(
                    (
                        GalleryHit(
                            uid=uid,
                            global_id=gid,
                            camera_id=cam,
                            class_name=cls_name,
                            t_start_ms=t0,
                            t_end_ms=t1,
                            plate_text=plate_text,
                            sim=1.0,
                            part_vis=(float(pv[0]), float(pv[1])),
                        ),
                        np.asarray(emb_l, dtype=np.float32),
                        np.asarray(alt_l, dtype=np.float32) if alt_l is not None else None,
                    )
                )
            return out
        assert self._py_core is not None
        return self._py_core.lookup_by_plate(plate_text)

    def search(
        self,
        query_emb: np.ndarray,
        *,
        exclude_cam: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        top_k: int = 10,
        query_part_vis: tuple[float, float] = (1.0, 1.0),
    ) -> list[GalleryHit]:
        if self._rust_core is not None:
            rows = self._rust_core.search(
                np.asarray(query_emb, dtype=np.float32).tolist(),
                exclude_cam=exclude_cam,
                allowed_classes=list(allowed_classes) if allowed_classes is not None else None,
                min_t_ms=int(min_t_ms) if min_t_ms is not None else None,
                max_t_ms=int(max_t_ms) if max_t_ms is not None else None,
                top_k=int(top_k),
                query_part_vis=(float(query_part_vis[0]), float(query_part_vis[1])),
            )
            return [
                GalleryHit(
                    uid=uid,
                    global_id=gid,
                    camera_id=cam,
                    class_name=cls_name,
                    t_start_ms=t0,
                    t_end_ms=t1,
                    plate_text=plate,
                    sim=float(sim),
                    part_vis=(float(pv[0]), float(pv[1])),
                )
                for uid, gid, cam, cls_name, t0, t1, plate, sim, pv in rows
            ]
        assert self._py_core is not None
        return self._py_core.search(
            query_emb,
            exclude_cam=exclude_cam,
            allowed_classes=allowed_classes,
            min_t_ms=min_t_ms,
            max_t_ms=max_t_ms,
            top_k=top_k,
            query_part_vis=query_part_vis,
        )
