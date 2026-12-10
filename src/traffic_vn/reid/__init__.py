"""All-Nano OSNet-AIN x0.5 Re-ID runtime primitives (zero torch/ultralytics dependencies)."""

from __future__ import annotations

from traffic_vn.reid.attributes import (
    bhattacharyya_distance,
    decode_attr_b64,
    encode_attr_b64,
    extract_lab_color_descriptor,
)
from traffic_vn.reid.embedder import (
    NanoReIDEmbedder,
    decode_embedding_f16_b64,
    detect_embedding_collapse,
    encode_embedding_f16_b64,
)
from traffic_vn.reid.pooling import DualPrototypePooler, TrackletPrototype, part_aware_cosine_sim
from traffic_vn.reid.quality_gate import KeyframeCandidate, LazyQualityGate, TriggerReason

__all__ = [
    "DualPrototypePooler",
    "KeyframeCandidate",
    "LazyQualityGate",
    "NanoReIDEmbedder",
    "TrackletPrototype",
    "TriggerReason",
    "bhattacharyya_distance",
    "decode_attr_b64",
    "decode_embedding_f16_b64",
    "detect_embedding_collapse",
    "encode_attr_b64",
    "encode_embedding_f16_b64",
    "extract_lab_color_descriptor",
    "part_aware_cosine_sim",
]
