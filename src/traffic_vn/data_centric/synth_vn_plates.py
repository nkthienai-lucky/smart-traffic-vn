"""Programmatic synthetic Vietnamese license plate generator (Pillow + OpenCV)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from traffic_vn.lpr.grammar import is_valid_vn_plate
from traffic_vn.lpr.rectify import split_and_concat_2line

_FONT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    Path("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf"),
)

# Valid Vietnamese province/agency numeric codes (11..99 excluding unused 13, 42, 44, 45, 46, 87).
_VALID_PROVINCES: tuple[str, ...] = tuple(
    f"{code:02d}" for code in range(11, 100) if code not in {13, 42, 44, 45, 46, 87}
)
_SERIES_LETTERS: tuple[str, ...] = tuple("ABCDEFGHKLMNPSTUVXYZ")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in _FONT_CANDIDATES:
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def sample_vn_plate_spec(rng: np.random.Generator) -> tuple[str, bool]:
    """Sample `(normalized_plate_text, is_two_line)` strictly satisfying `is_valid_vn_plate`."""
    prov = _VALID_PROVINCES[int(rng.integers(0, len(_VALID_PROVINCES)))]
    l1 = _SERIES_LETTERS[int(rng.integers(0, len(_SERIES_LETTERS)))]
    roll = float(rng.random())
    if roll < 0.35:
        # 1-line or 2-line car plate: 30H-123.45 / 30H-1234
        tail_len = 5 if rng.random() < 0.78 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{prov}{l1}{tail}"
        two_line = bool(rng.random() < 0.40)
    elif roll < 0.92:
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
    else:
        # Electric / special prefix (MĐ / TĐ / LD / KT)
        prefix2 = ("MĐ", "TĐ", "LD", "KT")[int(rng.integers(0, 4))]
        mid = (
            str(int(rng.integers(1, 10))) if prefix2 in {"MĐ", "TĐ"} and rng.random() < 0.7 else ""
        )
        tail_len = 5 if rng.random() < 0.80 else 4
        tail = "".join(str(int(d)) for d in rng.integers(0, 10, size=tail_len))
        plate = f"{prov}{prefix2}{mid}{tail}"
        two_line = True

    if not is_valid_vn_plate(plate):
        plate = f"{prov}{l1}12345"
    return plate, two_line


def _format_plate_lines(plate: str, *, two_line: bool, rng: np.random.Generator) -> list[str]:
    if not two_line:
        sep = "-" if rng.random() < 0.7 else " "
        if len(plate) >= 8:
            return [f"{plate[:3]}{sep}{plate[3:6]}.{plate[6:]}"]
        return [f"{plate[:3]}{sep}{plate[3:]}"]

    # Split prefix (first 3 or 4 chars) and numeric tail
    split_idx = 4 if len(plate) >= 9 or (len(plate) == 8 and not plate[3].isdigit()) else 3
    if len(plate) >= 8 and plate[2].isalpha() and (plate[3].isdigit() or plate[3].isalpha()):
        split_idx = 4 if len(plate) >= 8 else 3
    # Keep car 3-char prefix (e.g. 30H + 12345) or moto 4-char prefix (59B1 + 12345)
    if len(plate) == 8 and plate[2].isalpha() and plate[3].isdigit():
        split_idx = 4 if rng.random() < 0.55 else 3
    top = plate[:split_idx]
    bot = plate[split_idx:]
    if len(top) >= 3 and rng.random() < 0.75:
        top = f"{top[:2]}-{top[2:]}"
    if len(bot) == 5 and rng.random() < 0.75:
        bot = f"{bot[:3]}.{bot[3:]}"
    return [top, bot]


def _pick_plate_palette(
    rng: np.random.Generator,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    r = float(rng.random())
    if r < 0.78:
        # White plate, dark ink
        bg = (int(rng.integers(205, 248)), int(rng.integers(205, 248)), int(rng.integers(200, 245)))
        fg = (int(rng.integers(10, 42)), int(rng.integers(10, 42)), int(rng.integers(10, 45)))
    elif r < 0.92:
        # Commercial yellow plate, dark ink
        bg = (int(rng.integers(210, 245)), int(rng.integers(170, 212)), int(rng.integers(25, 65)))
        fg = (int(rng.integers(12, 38)), int(rng.integers(12, 38)), int(rng.integers(12, 38)))
    else:
        # Government blue plate, white ink
        bg = (int(rng.integers(18, 55)), int(rng.integers(55, 105)), int(rng.integers(155, 210)))
        fg = (int(rng.integers(220, 250)), int(rng.integers(220, 250)), int(rng.integers(220, 250)))
    return bg, fg


def _render_degraded_plate(
    lines: list[str],
    *,
    two_line: bool,
    out_wh: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    bg_rgb, fg_rgb = _pick_plate_palette(rng)
    if two_line:
        cw, ch = 160, 120
        img = Image.new("RGB", (cw, ch), bg_rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, cw - 3, ch - 3], outline=fg_rgb, width=int(rng.integers(2, 4)))
        f_top = _load_font(int(rng.integers(36, 44)))
        f_bot = _load_font(int(rng.integers(38, 46)))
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
        font = _load_font(int(rng.integers(34, 42)))
        draw.text(
            (cw // 2 + int(rng.integers(-4, 5)), ch // 2 + int(rng.integers(-3, 4))),
            lines[0],
            fill=fg_rgb,
            font=font,
            anchor="mm",
        )

    bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # Subtle perspective / rotation before 2-line split so training covers imperfect rectification.
    if rng.random() < 0.70:
        h, w = bgr.shape[:2]
        dx = 0.04 * w
        dy = 0.05 * h
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * np.array(
            [dx, dy], dtype=np.float32
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        bgr = cv2.warpPerspective(bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if two_line:
        rect = split_and_concat_2line(bgr, canonical_2line_wh=(96, 72), out_wh=out_wh)
    else:
        rect = cv2.resize(bgr, out_wh, interpolation=cv2.INTER_AREA)

    # Low-res blur + shadow + noise matching real street crops
    if rng.random() < 0.65:
        scale = float(rng.uniform(0.45, 0.85))
        lw = max(24, int(round(out_wh[0] * scale)))
        lh = max(10, int(round(out_wh[1] * scale)))
        down = cv2.resize(rect, (lw, lh), interpolation=cv2.INTER_AREA)
        rect = cv2.resize(down, out_wh, interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / float(k)
        rect = cv2.filter2D(rect, -1, kernel)

    if rng.random() < 0.45:
        grad = np.linspace(
            float(rng.uniform(0.70, 1.0)),
            float(rng.uniform(0.75, 1.12)),
            out_wh[0],
            dtype=np.float32,
        )[None, :, None]
        rect = np.clip(rect.astype(np.float32) * grad, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.45:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=rect.shape).astype(np.float32)
        rect = np.clip(rect.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return np.asarray(rect, dtype=np.uint8)


def generate_synthetic_vn_plates(
    count: int,
    *,
    out_wh: tuple[int, int] = (160, 40),
    seed: int = 42,
) -> tuple[list[np.ndarray], list[str]]:
    """Generate `(crops_bgr, normalized_labels)` synthetic Vietnamese license plates."""
    rng = np.random.default_rng(seed)
    crops: list[np.ndarray] = []
    labels: list[str] = []
    for _ in range(max(0, int(count))):
        plate, two_line = sample_vn_plate_spec(rng)
        lines = _format_plate_lines(plate, two_line=two_line, rng=rng)
        crop = _render_degraded_plate(lines, two_line=two_line, out_wh=out_wh, rng=rng)
        crops.append(crop)
        labels.append(plate)
    return crops, labels
