"""Streaming cross-camera vector gallery backed by cv_edge_sdk.reid.gallery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from cv_edge_sdk.observability.errors import AppError as SdkAppError
from cv_edge_sdk.reid.gallery import (
    GalleryHit as SdkGalleryHit,
)
from cv_edge_sdk.reid.gallery import (
    PythonVectorGallery as SdkPythonVectorGallery,
)
from cv_edge_sdk.reid.gallery import (
    VectorGallery as SdkVectorGallery,
)

from traffic_vn.errors import P2_ERROR_REGISTRY, wrap_sdk_error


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


def _to_p2_hit(hit: SdkGalleryHit) -> GalleryHit:
    return GalleryHit(
        uid=hit.uid,
        global_id=hit.global_id,
        camera_id=hit.camera_id,
        class_name=hit.class_label,
        t_start_ms=hit.t_start_ms,
        t_end_ms=hit.t_end_ms,
        plate_text=hit.exact_key,
        sim=hit.sim,
        part_vis=hit.part_vis,
    )


class PythonVectorGallery:
    """Exact-parity pure-NumPy streaming gallery delegating to cv-edge-sdk."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = int(dim)
        self._sdk = SdkPythonVectorGallery(
            dim=self.dim,
            part_layout="tri_part_256_128_128",
            registry=P2_ERROR_REGISTRY,
        )

    def __len__(self) -> int:
        return len(self._sdk)

    def clear(self) -> None:
        self._sdk.clear()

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
        ek = plate_text if plate_text else None
        try:
            self._sdk.upsert(
                uid,
                global_id,
                camera_id,
                class_name,
                int(t_start_ms),
                int(t_end_ms),
                emb,
                alt_emb=alt_emb,
                part_vis=part_vis,
                exact_key=ek,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

    def update_global_id(self, old_gid: str, new_gid: str) -> int:
        return self._sdk.rebind_global_id(old_gid, new_gid)

    def evict_older_than(self, cutoff_ms: int) -> int:
        return self._sdk.evict_older_than(int(cutoff_ms))

    def lookup_by_plate(
        self, plate_text: str
    ) -> list[tuple[GalleryHit, np.ndarray, np.ndarray | None]]:
        if not plate_text:
            return []
        hits = self._sdk.lookup_exact_key(plate_text, include_embeddings=True)
        out: list[tuple[GalleryHit, np.ndarray, np.ndarray | None]] = []
        for h in hits:
            emb = h.emb if h.emb is not None else np.zeros(self.dim, dtype=np.float32)
            out.append((_to_p2_hit(h), emb, h.alt_emb))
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
        try:
            hits = self._sdk.search(
                query_emb,
                top_k=top_k,
                allowed_classes=allowed_classes,
                exclude_camera_id=exclude_cam,
                min_t_ms=min_t_ms,
                max_t_ms=max_t_ms,
                min_sim=-1.0,
                part_vis_q=query_part_vis,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_p2_hit(h) for h in hits]


class StreamingVectorGallery:
    """Unified streaming MTMC gallery delegating to cv_edge_sdk.reid.gallery.VectorGallery."""

    def __init__(self, dim: int = 512, *, use_rust: bool = True) -> None:
        self.dim = int(dim)
        self._sdk = SdkVectorGallery(
            dim=self.dim,
            part_layout="tri_part_256_128_128",
            backend="auto" if use_rust else "python",
            registry=P2_ERROR_REGISTRY,
        )

    @property
    def uses_rust(self) -> bool:
        return self._sdk.backend_name == "rust"

    def __len__(self) -> int:
        return len(self._sdk)

    def clear(self) -> None:
        self._sdk.clear()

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
        ek = plate_text if plate_text else None
        try:
            self._sdk.upsert(
                uid,
                global_id,
                camera_id,
                class_name,
                int(t_start_ms),
                int(t_end_ms),
                emb,
                alt_emb=alt_emb,
                part_vis=part_vis,
                exact_key=ek,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

    def update_global_id(self, old_gid: str, new_gid: str) -> int:
        return self._sdk.rebind_global_id(old_gid, new_gid)

    def evict_older_than(self, cutoff_ms: int) -> int:
        return self._sdk.evict_older_than(int(cutoff_ms))

    def lookup_by_plate(
        self, plate_text: str
    ) -> list[tuple[GalleryHit, np.ndarray, np.ndarray | None]]:
        if not plate_text:
            return []
        hits = self._sdk.lookup_exact_key(plate_text, include_embeddings=True)
        out: list[tuple[GalleryHit, np.ndarray, np.ndarray | None]] = []
        for h in hits:
            emb = h.emb if h.emb is not None else np.zeros(self.dim, dtype=np.float32)
            out.append((_to_p2_hit(h), emb, h.alt_emb))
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
        try:
            hits = self._sdk.search(
                query_emb,
                top_k=top_k,
                allowed_classes=allowed_classes,
                exclude_camera_id=exclude_cam,
                min_t_ms=min_t_ms,
                max_t_ms=max_t_ms,
                min_sim=-1.0,
                part_vis_q=query_part_vis,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_p2_hit(h) for h in hits]
