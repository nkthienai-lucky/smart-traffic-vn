"""Vietnamese license plate grammar (Circular 24/2023 & 79/2024) and confusion correction."""

from __future__ import annotations

import re

import numpy as np

VN_OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"
_CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(VN_OCR_ALPHABET)}

# Confusions when an OCR slot strictly requires a digit ('0'-'9').
_DIGIT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "O": ("0",),
    "D": ("0",),
    "Đ": ("0",),
    "Q": ("0",),
    "I": ("1",),
    "L": ("1",),
    "Z": ("2",),
    "A": ("4",),
    "S": ("5",),
    "G": ("6",),
    "T": ("7",),
    "B": ("8",),
}

# Confusions when an OCR slot strictly requires a letter ('A'-'Z', 'Đ').
_LETTER_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("D", "O", "Đ"),
    "1": ("I", "L"),
    "2": ("Z",),
    "4": ("A",),
    "5": ("S",),
    "6": ("G",),
    "7": ("T",),
    "8": ("B",),
    "D": ("Đ",),
}

_MILITARY_PREFIXES = (
    r"AA|AB|AC|AD|AT|AV|BB|BC|BH|BK|BL|BP|BT|BV|CA|CB|CH|CM|CP|CR|"
    r"DB|HA|HB|HC|HD|HE|HH|HL|HN|HQ|HT|KA|KB|KC|KD|KH|KP|KT|KV|LA|LB|LD|"
    r"LK|LP|LS|LT|PA|PB|PC|PH|PK|PM|PP|PQ|PT|PX|PY|QA|QB|QH|QK|QM|QP|QT|"
    r"TC|TH|TK|TM|TR|TT|VB|VC|VK|VT"
)

_UNASSIGNED_PROVINCES: frozenset[int] = frozenset({13, 42, 44, 45, 46, 87})

# Civil & special VN plate patterns after stripping separators (-, ., space).
# Standard civil series letters exclude I, J, O, Q, W; province codes start at 11..99.
VN_PLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:1[1-9]|[2-9][0-9])[A-HK-NPR-VXYZ][0-9]{4,5}$"),  # Civil car: 30H12345
    re.compile(
        r"^(?:1[1-9]|[2-9][0-9])[A-HK-NPR-VXYZ][A-HK-NPR-VXYZ0-9][0-9]{4,5}$"
    ),  # Motorbike/2-letter: 59Y173281
    re.compile(
        r"^(?:1[1-9]|[2-9][0-9])(?:MĐ|TĐ)[0-9]?[0-9]{4,5}$"
    ),  # Electric motorbike: 60MĐ101657, 50TĐ03010
    re.compile(r"^(?:1[1-9]|[2-9][0-9])(?:LD|KT|NG|NN|QT|CV|DA|MK|MD|TD|HC)[0-9]{4,5}$"),
    re.compile(r"^(?:1[1-9]|[2-9][0-9])(?:NG|NN|QT|CV)[0-9]{5,7}$"),
    re.compile(rf"^(?:{_MILITARY_PREFIXES})[0-9]{{4,5}}$"),
)

# Role templates by plate length ('D'=digit, 'L'=letter, 'A'=alphanumeric)
_TEMPLATES_BY_LEN: dict[int, tuple[str, ...]] = {
    6: ("LLDDDD",),
    7: ("DDLDDDD", "LLDDDDD"),
    8: ("DDLDDDDD", "DDLADDDD", "DDLLDDDD"),
    9: ("DDLADDDDD", "DDLLDDDDD"),
    10: ("DDLLDDDDDD",),
    11: ("DDLLDDDDDDD",),
}


def normalize_plate_text(raw: str) -> str:
    """Uppercase, unify U+00D0 to Đ, strip separators, and filter to VN_OCR_ALPHABET."""
    up = raw.strip().upper().replace("\u00d0", "Đ")
    return re.sub(r"[^A-Z0-9Đ]", "", up)


def is_valid_vn_plate(norm_text: str) -> bool:
    """Check normalized plate text against Vietnamese license plate grammar."""
    if not norm_text:
        return False
    if len(norm_text) >= 2 and norm_text[0].isdigit() and norm_text[1].isdigit():
        prov = int(norm_text[:2])
        if prov < 11 or prov in _UNASSIGNED_PROVINCES:
            return False
    return any(pat.fullmatch(norm_text) is not None for pat in VN_PLATE_PATTERNS)


def _slot_candidates(
    ch: str,
    role: str,
    pos_probs: np.ndarray | None,
) -> list[tuple[str, int, float]]:
    """Return (candidate_char, edit_cost, prob_score) sorted best-first for a position."""
    cands: list[tuple[str, int, float]] = []

    def _prob(c: str) -> float:
        if pos_probs is None:
            return 1.0
        idx = _CHAR_TO_IDX.get(c)
        if idx is None or idx >= len(pos_probs):
            return 0.0
        return float(pos_probs[idx])

    if role == "D":
        if "0" <= ch <= "9":
            cands.append((ch, 0, _prob(ch)))
        else:
            for alt in _DIGIT_CONFUSIONS.get(ch, ()):
                cands.append((alt, 1, _prob(alt)))
            if pos_probs is not None:
                digit_slice = pos_probs[:10]
                best_d = str(int(np.argmax(digit_slice)))
                p_val = float(digit_slice[int(best_d)])
                if p_val >= 0.10 and all(c != best_d for c, _, _ in cands):
                    cands.append((best_d, 1, p_val))
    elif role == "L":
        if ("A" <= ch <= "Z") or ch == "Đ":
            cands.append((ch, 0, _prob(ch)))
        for alt in _LETTER_CONFUSIONS.get(ch, ()):
            if all(c != alt for c, _, _ in cands):
                cands.append((alt, 1, _prob(alt)))
        if pos_probs is not None:
            letter_slice = pos_probs[10:]
            top_offsets = np.argsort(letter_slice)[::-1][:2]
            for offset_np in top_offsets:
                offset = int(offset_np)
                best_l = VN_OCR_ALPHABET[10 + offset]
                p_val = float(letter_slice[offset])
                if p_val >= 0.10 and all(c != best_l for c, _, _ in cands):
                    cands.append((best_l, 1, p_val))
    else:  # 'A' alphanumeric (can also convert D->Đ for TĐ/MĐ slots)
        cands.append((ch, 0, _prob(ch)))
        for alt in _LETTER_CONFUSIONS.get(ch, ()) + _DIGIT_CONFUSIONS.get(ch, ()):
            if all(c != alt for c, _, _ in cands):
                cands.append((alt, 1, _prob(alt)))
    return cands


def correct_plate_with_grammar(
    raw_text: str,
    char_probs: np.ndarray | None = None,
    *,
    max_edits: int = 3,
) -> tuple[str, bool]:
    """Apply position-aware VN confusion correction without inventing characters."""
    norm = normalize_plate_text(raw_text)
    if not norm:
        return "", False
    if is_valid_vn_plate(norm):
        return norm, True

    if char_probs is not None and char_probs.shape != (len(norm), len(VN_OCR_ALPHABET)):
        probs_aligned: np.ndarray | None = None
    else:
        probs_aligned = char_probs

    templates = _TEMPLATES_BY_LEN.get(len(norm), ())
    best_valid: tuple[int, float, str] | None = None

    for tmpl in templates:
        slot_lists: list[list[tuple[str, int, float]]] = []
        possible = True
        for i, role in enumerate(tmpl):
            opts = _slot_candidates(
                norm[i], role, probs_aligned[i] if probs_aligned is not None else None
            )
            if not opts:
                possible = False
                break
            slot_lists.append(opts)
        if not possible:
            continue

        # Bounded beam/DFS over slot candidates keeping total_edits <= max_edits.
        def _search(
            pos: int,
            edits: int,
            prob_sum: float,
            acc: list[str],
            *,
            slots: list[list[tuple[str, int, float]]] = slot_lists,
        ) -> None:
            nonlocal best_valid
            if pos == len(slots):
                cand = "".join(acc)
                if is_valid_vn_plate(cand):
                    score = (edits, -prob_sum, cand)
                    if best_valid is None or (score[0], score[1]) < (best_valid[0], best_valid[1]):
                        best_valid = score
                return
            for ch_cand, cost, p in slots[pos]:
                if edits + cost > max_edits:
                    continue
                acc.append(ch_cand)
                _search(pos + 1, edits + cost, prob_sum + p, acc)
                acc.pop()

        _search(0, 0, 0.0, [])

    if best_valid is not None:
        return best_valid[2], True
    return norm, False
