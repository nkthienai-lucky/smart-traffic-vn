"""Canonical 6-class Vietnamese traffic taxonomy and COCO mapping."""

from __future__ import annotations

CANONICAL_CLASSES: dict[int, str] = {
    0: "motorbike",
    1: "car",
    2: "bus",
    3: "truck",
    4: "bicycle",
    5: "person",
}

CANONICAL_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in CANONICAL_CLASSES.items()}

COCO_TO_CANONICAL: dict[int, int] = {
    3: 0,  # motorcycle -> motorbike
    2: 1,  # car -> car
    5: 2,  # bus -> bus
    7: 3,  # truck -> truck
    1: 4,  # bicycle -> bicycle
    0: 5,  # person -> person
}


def map_coco_class(coco_id: int) -> int | None:
    """Map a COCO class ID to the canonical class ID, or None if out of scope."""
    return COCO_TO_CANONICAL.get(coco_id)
