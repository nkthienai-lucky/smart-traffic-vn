"""All-Nano Multi-Modal LPR + Visual Re-ID + ST Graph MTMC subsystem (zero torch)."""

from __future__ import annotations

from traffic_vn.mtmc.associator import (
    OfflineMtmcAssociator,
    OnlineMtmcAssociator,
    TrackletObservation,
)
from traffic_vn.mtmc.gallery import GalleryHit, PythonVectorGallery, StreamingVectorGallery
from traffic_vn.mtmc.ocr_fusion import (
    class_compatibility_penalty,
    normalize_plate_text,
    vn_ocr_confusion_distance,
)
from traffic_vn.mtmc.topology import (
    CameraProjector,
    SpatioTemporalGraph,
    StCheckResult,
    TransitionEdge,
    ZoneTransitionEdge,
)

__all__ = [
    "CameraProjector",
    "GalleryHit",
    "OfflineMtmcAssociator",
    "OnlineMtmcAssociator",
    "PythonVectorGallery",
    "SpatioTemporalGraph",
    "StCheckResult",
    "StreamingVectorGallery",
    "TrackletObservation",
    "TransitionEdge",
    "ZoneTransitionEdge",
    "class_compatibility_penalty",
    "normalize_plate_text",
    "vn_ocr_confusion_distance",
]
