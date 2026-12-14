"""Programmatic synthetic Vietnamese license plate generator (Pillow + OpenCV)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from traffic_vn.lpr.grammar import is_valid_vn_plate
from traffic_vn.lpr.rectify import split_and_concat_2line

_FONT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    Path("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf"),
    Path("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"),
    Path("/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf"),
    Path("/usr/share/fonts/truetype/ubuntu/Ubuntu[wdth,wght].ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
)

# Valid Vietnamese province/agency numeric codes (11..99 excluding unused 13, 42, 44, 45, 46, 87).
_VALID_PROVINCES: tuple[str, ...] = tuple(
    f"{code:02d}" for code in range(11, 100) if code not in {13, 42, 44, 45, 46, 87}
)
_SERIES_LETTERS: tuple[str, ...] = tuple("ABCDEFGHKLMNPSTUVXYZ")
_MILITARY_PREFIXES: tuple[str, ...] = (
    "AA",
    "AB",
    "AC",
    "AD",
    "AT",
    "AV",
    "BB",
    "BC",
    "BH",
    "BK",
    "BL",
    "BP",
    "BT",
    "BV",
    "CA",
    "CB",
    "CH",
    "CM",
    "CP",
    "CR",
    "DB",
    "HA",
    "HB",
    "HC",
    "HD",
    "HE",
    "HH",
    "HL",
    "HN",
    "HQ",
    "HT",
    "KA",
    "KB",
    "KC",
    "KD",
    "KH",
    "KP",
    "KT",
    "KV",
    "LA",
    "LB",
    "LD",
    "LK",
    "LP",
    "LS",
    "LT",
    "PA",
    "PB",
    "PC",
    "PH",
    "PK",
    "PM",
    "PP",
    "PQ",
    "PT",
    "PX",
    "PY",
    "QA",
    "QB",
    "QH",
    "QK",
    "QM",
    "QP",
    "QT",
    "TC",
    "TH",
    "TK",
    "TM",
    "TR",
    "TT",
    "VB",
    "VC",
    "VK",
    "VT",
)


@lru_cache(maxsize=1)
def _load_available_fonts() -> tuple[Path, ...]:
    """Return installed system TrueType font paths verified loadable by Pillow."""
    avail: list[Path] = []
    for cand in _FONT_CANDIDATES:
        if not cand.is_file():
            continue
        try:
            ImageFont.truetype(str(cand), size=32)
            avail.append(cand)
        except OSError:
            continue
    return tuple(avail)


def _load_font(
    size: int,
    rng: np.random.Generator | None = None,
    fonts: Sequence[Path] | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    avail = tuple(fonts) if fonts is not None else _load_available_fonts()
    if avail:
        order = list(avail)
        if rng is not None and len(order) > 1:
            start = int(rng.integers(0, len(order)))
            order = order[start:] + order[:start]
        for cand in order:
            try:
                return ImageFont.truetype(str(cand), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sample_vn_plate_spec_with_kind(
    rng: np.random.Generator,
) -> tuple[str, bool, bool, bool]:
    """Sample `(normalized_plate_text, is_two_line, is_motorbike, is_military)`."""
    prov = _VALID_PROVINCES[int(rng.integers(0, len(_VALID_PROVINCES)))]
    l1 = _SERIES_LETTERS[int(rng.integers(0, len(_SERIES_LETTERS)))]
    roll = float(rng.random())
    is_motorbike = False
    is_military = False
    if roll < 0.33:
        # 1-line or 2-line car plate: 30H-123.45 / 30H-1234
        tail_len = 5 if rng.random() < 0.78 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{prov}{l1}{tail}"
        two_line = bool(rng.random() < 0.40)
    elif roll < 0.86:
        # Motorbike 2-line plate: 29B1-123.45 / 59Y1-73281
        s2 = (
            str(int(rng.integers(1, 10)))
            if rng.random() < 0.80
            else _SERIES_LETTERS[int(rng.integers(0, len(_SERIES_LETTERS)))]
        )
        tail_len = 5 if rng.random() < 0.85 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{prov}{l1}{s2}{tail}"
        two_line = bool(rng.random() < 0.88)
        is_motorbike = True
    elif roll < 0.94:
        # Electric / special prefix (MĐ / TĐ / LD / KT)
        prefix2 = ("MĐ", "TĐ", "LD", "KT")[int(rng.integers(0, 4))]
        mid = (
            str(int(rng.integers(1, 10))) if prefix2 in {"MĐ", "TĐ"} and rng.random() < 0.7 else ""
        )
        tail_len = 5 if rng.random() < 0.80 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{prov}{prefix2}{mid}{tail}"
        two_line = True
        is_motorbike = True
    else:
        # Red military plate: e.g. TM12345 / AA1234
        mil_prefix = _MILITARY_PREFIXES[int(rng.integers(0, len(_MILITARY_PREFIXES)))]
        tail_len = 5 if rng.random() < 0.70 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{mil_prefix}{tail}"
        two_line = bool(rng.random() < 0.55)
        is_military = True

    if not is_valid_vn_plate(plate):
        plate = f"{prov}{l1}12345"
        is_motorbike = False
        is_military = False
    return plate, two_line, is_motorbike, is_military


def sample_vn_plate_spec(rng: np.random.Generator) -> tuple[str, bool]:
    """Sample `(normalized_plate_text, is_two_line)` strictly satisfying `is_valid_vn_plate`."""
    plate, two_line, _, _ = _sample_vn_plate_spec_with_kind(rng)
    return plate, two_line


def _format_plate_lines(
    plate: str,
    *,
    two_line: bool,
    rng: np.random.Generator,
    is_motorbike: bool | None = None,
) -> list[str]:
    """Format plate text into 1-line or 2-line display strings without prefix mis-splits."""
    is_mil_prefix = len(plate) >= 2 and plate[:2].isalpha()
    if not two_line:
        sep = "-" if rng.random() < 0.7 else " "
        if is_mil_prefix:
            if len(plate) == 7 and rng.random() < 0.65:
                return [f"{plate[:2]}{sep}{plate[2:5]}.{plate[5:]}"]
            return [f"{plate[:2]}{sep}{plate[2:]}"]
        if len(plate) >= 8:
            split_1l = (
                4
                if (
                    is_motorbike is True
                    or len(plate) >= 9
                    or (len(plate) == 8 and plate[3].isalpha())
                )
                else 3
            )
            tail = plate[split_1l:]
            if len(tail) == 5:
                return [f"{plate[:split_1l]}{sep}{tail[:3]}.{tail[3:]}"]
            return [f"{plate[:split_1l]}{sep}{tail}"]
        return [f"{plate[:3]}{sep}{plate[3:]}"]

    # Deterministic prefix/tail split:
    # - military 2-letter prefix: 2 chars (AA / 12345)
    # - electric 5-char prefix (60MĐ1 / 01657): 5 chars when len >= 10 and plate[4] is digit
    # - motorbike 4-char prefix (59A1 / 23456 or 59MA / 12345 or 59A1 / 2345): 4 chars
    # - civil car 3-char prefix (30H / 12345 or 30H / 1234): 3 chars
    if is_mil_prefix:
        split_idx = 2
    elif len(plate) >= 10 and plate[4].isdigit():
        split_idx = 5
    elif len(plate) >= 9:
        split_idx = 4
    elif len(plate) == 8:
        split_idx = 4 if (is_motorbike is True or not plate[3].isdigit()) else 3
    else:
        split_idx = 3

    top = plate[:split_idx]
    bot = plate[split_idx:]
    if len(top) >= 3 and rng.random() < 0.75:
        top = f"{top[:2]}-{top[2:]}"
    if len(bot) == 5 and rng.random() < 0.75:
        bot = f"{bot[:3]}.{bot[3:]}"
    return [top, bot]


def _pick_plate_palette(
    rng: np.random.Generator,
    *,
    style: Literal["white", "yellow", "blue", "red"] | None = None,
    is_military: bool = False,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Select `(bg_rgb, fg_rgb)` palette across white, yellow, blue, and red military plates."""
    chosen = style
    if chosen is None:
        if is_military:
            chosen = "red"
        else:
            r = float(rng.random())
            if r < 0.70:
                chosen = "white"
            elif r < 0.85:
                chosen = "yellow"
            elif r < 0.94:
                chosen = "blue"
            else:
                chosen = "red"

    if chosen == "white":
        # White plate, dark ink
        bg = (int(rng.integers(205, 248)), int(rng.integers(205, 248)), int(rng.integers(200, 245)))
        fg = (int(rng.integers(10, 42)), int(rng.integers(10, 42)), int(rng.integers(10, 45)))
    elif chosen == "yellow":
        # Commercial yellow plate, dark ink
        bg = (int(rng.integers(210, 245)), int(rng.integers(170, 212)), int(rng.integers(25, 65)))
        fg = (int(rng.integers(12, 38)), int(rng.integers(12, 38)), int(rng.integers(12, 38)))
    elif chosen == "blue":
        # Government blue plate, white ink
        bg = (int(rng.integers(18, 55)), int(rng.integers(55, 105)), int(rng.integers(155, 210)))
        fg = (int(rng.integers(220, 250)), int(rng.integers(220, 250)), int(rng.integers(220, 250)))
    else:
        # Red military plate, white ink
        bg = (int(rng.integers(155, 215)), int(rng.integers(18, 52)), int(rng.integers(18, 52)))
        fg = (int(rng.integers(225, 252)), int(rng.integers(225, 252)), int(rng.integers(225, 252)))
    return bg, fg


def _draw_plate_rivets(
    draw: ImageDraw.ImageDraw,
    *,
    cw: int,
    ch: int,
    two_line: bool,
    rng: np.random.Generator,
) -> None:
    """Draw subtle mounting rivets/screws near corners without occluding text."""
    if rng.random() >= 0.75:
        return
    r = int(rng.integers(2, 4))
    shade = int(rng.integers(60, 145))
    rivet_fill = (shade, shade, shade)
    rivet_outline = (max(0, shade - 35), max(0, shade - 35), max(0, shade - 35))
    xs = (int(0.08 * cw), int(0.92 * cw)) if not two_line else (int(0.11 * cw), int(0.89 * cw))
    ys = (int(0.16 * ch),) if not two_line else (int(0.11 * ch), int(0.89 * ch))
    for rx in xs:
        for ry in ys:
            if rng.random() < 0.85:
                draw.ellipse(
                    [rx - r, ry - r, rx + r, ry + r], fill=rivet_fill, outline=rivet_outline
                )


def _apply_plate_degradations(
    bgr: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply perspective, glare, multi-angle motion blur, downscale, shadow, and noise."""
    out = bgr
    h, w = out.shape[:2]

    # Perspective / tilt warp
    if rng.random() < 0.70:
        dx = 0.04 * w
        dy = 0.05 * h
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * np.array(
            [dx, dy], dtype=np.float32
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Specular glare highlight
    if rng.random() < 0.35:
        glare = np.zeros((h, w), dtype=np.float32)
        cx = int(rng.integers(max(1, w // 6), max(2, (5 * w) // 6)))
        cy = int(rng.integers(max(1, h // 6), max(2, (5 * h) // 6)))
        ax1 = max(8, int(rng.uniform(0.15, 0.38) * w))
        ax2 = max(6, int(rng.uniform(0.12, 0.35) * h))
        ang = float(rng.uniform(-45.0, 45.0))
        cv2.ellipse(glare, (cx, cy), (ax1, ax2), ang, 0.0, 360.0, 1.0, -1)
        glare = np.asarray(
            cv2.GaussianBlur(glare, (0, 0), sigmaX=max(3.0, 0.08 * w)),
            dtype=np.float32,
        )
        strength = float(rng.uniform(25.0, 78.0))
        out = np.clip(out.astype(np.float32) + glare[:, :, None] * strength, 0.0, 255.0).astype(
            np.uint8
        )

    # Low-res downscale blur
    if rng.random() < 0.65:
        scale = float(rng.uniform(0.45, 0.85))
        lw = max(24, int(round(w * scale)))
        lh = max(12, int(round(h * scale)))
        down = cv2.resize(out, (lw, lh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

    # Multi-angle motion blur
    if rng.random() < 0.40:
        k = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        angle = float(rng.uniform(-45.0, 45.0))
        rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
        kernel = np.asarray(
            cv2.warpAffine(kernel, rot, (k, k), flags=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        ksum = float(kernel.sum())
        if ksum > 1e-6:
            kernel /= ksum
        else:
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / float(k)
        out = cv2.filter2D(out, -1, kernel)

    # Illumination / shadow gradient
    if rng.random() < 0.45:
        grad = np.linspace(
            float(rng.uniform(0.70, 1.0)),
            float(rng.uniform(0.75, 1.12)),
            w,
            dtype=np.float32,
        )[None, :, None]
        out = np.clip(out.astype(np.float32) * grad, 0.0, 255.0).astype(np.uint8)

    # Sensor noise
    if rng.random() < 0.45:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return np.asarray(out, dtype=np.uint8)


def _render_degraded_plate(
    lines: list[str],
    *,
    two_line: bool,
    out_wh: tuple[int, int],
    rng: np.random.Generator,
    is_military: bool = False,
    style: Literal["white", "yellow", "blue", "red"] | None = None,
    degrade_before_split: bool = True,
) -> np.ndarray:
    bg_rgb, fg_rgb = _pick_plate_palette(rng, style=style, is_military=is_military)
    if two_line:
        cw, ch = 160, 120
        img = Image.new("RGB", (cw, ch), bg_rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, cw - 3, ch - 3], outline=fg_rgb, width=int(rng.integers(2, 4)))
        _draw_plate_rivets(draw, cw=cw, ch=ch, two_line=True, rng=rng)
        f_top = _load_font(int(rng.integers(34, 42)), rng=rng)
        f_bot = _load_font(int(rng.integers(36, 44)), rng=rng)
        y_jit1 = int(rng.integers(-4, 5))
        y_jit2 = int(rng.integers(-4, 5))
        draw.text(
            (cw // 2, int(ch * 0.27) + y_jit1), lines[0], fill=fg_rgb, font=f_top, anchor="mm"
        )
        draw.text(
            (cw // 2, int(ch * 0.72) + y_jit2), lines[1], fill=fg_rgb, font=f_bot, anchor="mm"
        )
    else:
        cw, ch = 260, 64
        img = Image.new("RGB", (cw, ch), bg_rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, cw - 3, ch - 3], outline=fg_rgb, width=int(rng.integers(2, 4)))
        _draw_plate_rivets(draw, cw=cw, ch=ch, two_line=False, rng=rng)
        font = _load_font(int(rng.integers(32, 40)), rng=rng)
        draw.text(
            (cw // 2 + int(rng.integers(-4, 5)), ch // 2 + int(rng.integers(-3, 4))),
            lines[0],
            fill=fg_rgb,
            font=font,
            anchor="mm",
        )

    bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    if degrade_before_split:
        bgr = _apply_plate_degradations(bgr, rng)

    if two_line:
        rect = split_and_concat_2line(bgr, canonical_2line_wh=(96, 72), out_wh=out_wh)
    else:
        rect = cv2.resize(bgr, out_wh, interpolation=cv2.INTER_AREA)

    if not degrade_before_split:
        rect = _apply_plate_degradations(rect, rng)

    return np.asarray(rect, dtype=np.uint8)


def generate_synthetic_vn_plates(
    count: int,
    *,
    out_wh: tuple[int, int] = (160, 40),
    seed: int = 42,
    degrade_before_split: bool = True,
) -> tuple[list[np.ndarray], list[str]]:
    """Generate `(crops_bgr, normalized_labels)` synthetic Vietnamese license plates."""
    rng = np.random.default_rng(seed)
    crops: list[np.ndarray] = []
    labels: list[str] = []
    for _ in range(max(0, int(count))):
        plate, two_line, is_moto, is_mil = _sample_vn_plate_spec_with_kind(rng)
        lines = _format_plate_lines(plate, two_line=two_line, rng=rng, is_motorbike=is_moto)
        crop = _render_degraded_plate(
            lines,
            two_line=two_line,
            out_wh=out_wh,
            rng=rng,
            is_military=is_mil,
            degrade_before_split=degrade_before_split,
        )
        crops.append(crop)
        labels.append(plate)
    return crops, labels
