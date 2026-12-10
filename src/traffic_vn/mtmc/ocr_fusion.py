"""Vietnamese OCR confusion-weighted edit distance and vehicle class compatibility."""

from __future__ import annotations

from traffic_vn.data_centric.taxonomy import normalize_canonical_class_name

_CONFUSION_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"0", "O", "D", "Q"}),
    frozenset({"1", "I", "L"}),
    frozenset({"2", "Z"}),
    frozenset({"4", "A"}),
    frozenset({"5", "S"}),
    frozenset({"6", "G"}),
    frozenset({"7", "T"}),
    frozenset({"8", "B"}),
    frozenset({"D", "Đ"}),
    frozenset({"F", "E"}),
)

_CONFUSION_PAIRS: set[tuple[str, str]] = set()
for _grp in _CONFUSION_GROUPS:
    for _a in _grp:
        for _b in _grp:
            if _a != _b:
                _CONFUSION_PAIRS.add((_a, _b))

_FOUR_WHEELER_CLASSES = frozenset({"car", "bus", "truck"})


def normalize_plate_text(text: str) -> str:
    """Normalize VN plate string by stripping separators and uppercasing."""
    return "".join(ch for ch in text.strip().upper() if ch.isalnum())


def vn_ocr_confusion_distance(plate_a: str, plate_b: str) -> float:
    """Compute VN confusion-weighted Levenshtein edit distance.

    Substitutions within visually similar VN characters (e.g., `0<->O/D`, `8<->B`, `1<->I/L`,
    `5<->S`, `D<->Đ`) cost `0.35`, while arbitrary substitutions, insertions, or deletions cost
    `1.0`.
    """
    a = normalize_plate_text(plate_a)
    b = normalize_plate_text(plate_b)
    if a == b:
        return 0.0
    m, n = len(a), len(b)
    if m == 0:
        return float(n)
    if n == 0:
        return float(m)

    prev = [float(j) for j in range(n + 1)]
    for i in range(1, m + 1):
        curr = [float(i)] + [0.0] * n
        ca = a[i - 1]
        for j in range(1, n + 1):
            cb = b[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif (ca, cb) in _CONFUSION_PAIRS:
                sub_cost = 0.35
            else:
                sub_cost = 1.0
            curr[j] = min(
                prev[j] + 1.0,
                curr[j - 1] + 1.0,
                prev[j - 1] + sub_cost,
            )
        prev = curr
    return float(prev[n])


def class_compatibility_penalty(cls_a: str, cls_b: str) -> float | None:
    """Return association cost penalty in `[0.0, 0.15]`, or `None` if hard-blocked."""
    ca = normalize_canonical_class_name(cls_a)
    cb = normalize_canonical_class_name(cls_b)
    if ca == cb:
        return 0.0
    if ca in _FOUR_WHEELER_CLASSES and cb in _FOUR_WHEELER_CLASSES:
        return 0.05
    if {ca, cb} == {"motorbike", "bicycle"}:
        return 0.15
    return None
