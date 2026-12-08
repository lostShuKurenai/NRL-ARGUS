"""Local pictorial assets, cached image resizing, and optional Hindi Devanagari strip rendering for ARGUS Assist UI V2."""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PICTOGRAM_DIR = PROJECT_ROOT / "assets" / "pictograms"

TILE_ASSET_MAP: Dict[str, str] = {
    "Water": "water",
    "Food": "meal",
    "Meal": "meal",
    "Toilet": "washroom",
    "Washroom": "washroom",
    "Help": "help",
    "Assistance": "help",
    "Medicine": "medicine",
    "Medicine request": "medicine",
    "Pain": "pain",
    "Repositioning": "repositioning",
    "Emergency help": "emergency",
    "Yes": "yes",
    "No": "no",
    "Family": "family",
    "Cancel": "cancel",
}

DEVANAGARI_FONT_CANDIDATES: Tuple[Path, ...] = (
    Path("/usr/share/fonts/noto/NotoSansDevanagariUI-Bold.ttf"),
    Path("/usr/share/fonts/noto/NotoSansDevanagariUI-Regular.ttf"),
    Path("/usr/share/fonts/noto/NotoSerifDevanagari-Regular.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
    Path("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf"),
)


def _find_devanagari_font_path() -> Optional[Path]:
    for cand in DEVANAGARI_FONT_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _draw_water_glass(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    # Outer drinking glass silhouette
    rim_l, rim_r, bot_l, bot_r = int(s * 0.24), int(s * 0.76), int(s * 0.31), int(s * 0.69)
    top_y, bot_y = int(s * 0.14), int(s * 0.88)
    d.polygon(
        [(rim_l, top_y), (rim_r, top_y), (bot_r, bot_y), (bot_l, bot_y)],
        fill=(220, 242, 255, 225),
        outline=(255, 255, 255, 255),
    )
    # Water fill inside glass
    w_top = int(s * 0.34)
    wl = int(rim_l + (bot_l - rim_l) * ((w_top - top_y) / (bot_y - top_y)) + 8)
    wr = int(rim_r - (rim_r - bot_r) * ((w_top - top_y) / (bot_y - top_y)) - 8)
    d.polygon(
        [(wl, w_top), (wr, w_top), (bot_r - 8, bot_y - 8), (bot_l + 8, bot_y - 8)],
        fill=(32, 165, 255, 250),
    )
    # Water surface ellipse & glass rim outline
    d.ellipse([wl, w_top - 10, wr, w_top + 12], fill=(95, 205, 255, 255), outline=(210, 248, 255, 255), width=3)
    d.ellipse([rim_l, top_y - 11, rim_r, top_y + 11], fill=(235, 248, 255, 190), outline=(255, 255, 255, 255), width=5)
    d.line([(rim_l, top_y), (bot_l, bot_y), (bot_r, bot_y), (rim_r, top_y)], fill=(255, 255, 255, 255), width=7)
    # Highlight reflection streak & droplet
    d.line([(int(s * 0.34), int(s * 0.26)), (int(s * 0.37), int(s * 0.78))], fill=(255, 255, 255, 210), width=7)
    return img


def _draw_indian_thali(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    # Stainless steel circular thali rim + inner base
    d.ellipse([int(s * 0.06), int(s * 0.06), int(s * 0.94), int(s * 0.94)], fill=(205, 214, 224, 255), outline=(255, 255, 255, 255), width=6)
    d.ellipse([int(s * 0.11), int(s * 0.11), int(s * 0.89), int(s * 0.89)], fill=(158, 170, 184, 255), outline=(230, 238, 245, 255), width=4)

    # Top-left katori: Yellow Dal
    d.ellipse([int(s * 0.21), int(s * 0.19), int(s * 0.47), int(s * 0.45)], fill=(238, 242, 246, 255), outline=(95, 108, 122, 255), width=4)
    d.ellipse([int(s * 0.24), int(s * 0.22), int(s * 0.44), int(s * 0.42)], fill=(248, 188, 28, 255))

    # Top-mid/right katori: Green Sabzi / Palak
    d.ellipse([int(s * 0.52), int(s * 0.18), int(s * 0.78), int(s * 0.44)], fill=(238, 242, 246, 255), outline=(95, 108, 122, 255), width=4)
    d.ellipse([int(s * 0.55), int(s * 0.21), int(s * 0.75), int(s * 0.41)], fill=(48, 165, 65, 255))

    # Bottom-left: Warm golden-tan Rotis / Chapatis (stacked pair)
    d.ellipse([int(s * 0.17), int(s * 0.49), int(s * 0.51), int(s * 0.81)], fill=(215, 164, 92, 255), outline=(145, 96, 40, 255), width=4)
    d.ellipse([int(s * 0.22), int(s * 0.53), int(s * 0.54), int(s * 0.83)], fill=(235, 186, 114, 255), outline=(158, 108, 48, 255), width=3)
    for bx, by in ((0.31, 0.62), (0.41, 0.67), (0.35, 0.74)):
        d.ellipse([int(s * bx), int(s * by), int(s * (bx + 0.045)), int(s * (by + 0.035))], fill=(142, 86, 32, 220))

    # Bottom-right: Steamed white Rice bowl + curry garnish
    d.ellipse([int(s * 0.54), int(s * 0.49), int(s * 0.83), int(s * 0.78)], fill=(246, 248, 252, 255), outline=(120, 132, 145, 255), width=4)
    d.ellipse([int(s * 0.65), int(s * 0.59), int(s * 0.73), int(s * 0.67)], fill=(215, 78, 32, 255))
    return img


def _draw_washroom(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    # Toilet cistern (tank) on left
    d.rounded_rectangle(
        [int(s * 0.20), int(s * 0.16), int(s * 0.42), int(s * 0.54)],
        radius=12,
        fill=(242, 248, 255, 255),
        outline=(45, 115, 210, 255),
        width=6,
    )
    # Flush button/handle
    d.rounded_rectangle([int(s * 0.26), int(s * 0.12), int(s * 0.36), int(s * 0.17)], radius=4, fill=(145, 200, 255, 255), outline=(45, 115, 210, 255), width=3)
    # Seat rim
    d.rounded_rectangle([int(s * 0.38), int(s * 0.47), int(s * 0.82), int(s * 0.55)], radius=8, fill=(205, 230, 255, 255), outline=(45, 115, 210, 255), width=5)
    # Bowl + pedestal
    d.polygon(
        [
            (int(s * 0.36), int(s * 0.55)),
            (int(s * 0.80), int(s * 0.55)),
            (int(s * 0.72), int(s * 0.72)),
            (int(s * 0.62), int(s * 0.74)),
            (int(s * 0.64), int(s * 0.88)),
            (int(s * 0.30), int(s * 0.88)),
            (int(s * 0.34), int(s * 0.55)),
        ],
        fill=(242, 248, 255, 255),
        outline=(45, 115, 210, 255),
    )
    d.line(
        [
            (int(s * 0.36), int(s * 0.55)),
            (int(s * 0.80), int(s * 0.55)),
            (int(s * 0.72), int(s * 0.72)),
            (int(s * 0.62), int(s * 0.74)),
            (int(s * 0.64), int(s * 0.88)),
            (int(s * 0.30), int(s * 0.88)),
            (int(s * 0.36), int(s * 0.55)),
        ],
        fill=(45, 115, 210, 255),
        width=6,
    )
    return img


def _draw_help_bell(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    # Top call-bell plunger
    d.rectangle([int(s * 0.45), int(s * 0.16), int(s * 0.55), int(s * 0.28)], fill=(255, 240, 140, 255), outline=(255, 255, 255, 255), width=3)
    d.rounded_rectangle([int(s * 0.39), int(s * 0.11), int(s * 0.61), int(s * 0.18)], radius=6, fill=(255, 210, 45, 255), outline=(255, 255, 255, 255), width=4)
    # Dome of service call bell
    d.pieslice([int(s * 0.17), int(s * 0.25), int(s * 0.83), int(s * 0.96)], start=180, end=360, fill=(255, 195, 35, 255), outline=(255, 255, 255, 255), width=6)
    # Base plinth
    d.rounded_rectangle([int(s * 0.11), int(s * 0.62), int(s * 0.89), int(s * 0.74)], radius=10, fill=(235, 65, 65, 255), outline=(255, 255, 255, 255), width=5)
    # Medical assistance cross badge overlaid cleanly on bell dome
    d.rectangle([int(s * 0.46), int(s * 0.35), int(s * 0.54), int(s * 0.56)], fill=(255, 255, 255, 255))
    d.rectangle([int(s * 0.395), int(s * 0.415), int(s * 0.605), int(s * 0.495)], fill=(255, 255, 255, 255))
    # Ringing arcs
    d.arc([int(s * 0.08), int(s * 0.20), int(s * 0.36), int(s * 0.52)], start=135, end=235, fill=(255, 245, 140, 255), width=7)
    d.arc([int(s * 0.64), int(s * 0.20), int(s * 0.92), int(s * 0.52)], start=-55, end=45, fill=(255, 245, 140, 255), width=7)
    return img


def _draw_medicine_pill(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.rounded_rectangle([int(s * 0.20), int(s * 0.34), int(s * 0.80), int(s * 0.66)], radius=40, fill=(255, 255, 255, 255), outline=(220, 235, 255, 255), width=5)
    d.rounded_rectangle([int(s * 0.20), int(s * 0.34), int(s * 0.52), int(s * 0.66)], radius=36, fill=(45, 165, 255, 255))
    d.line([(int(s * 0.50), int(s * 0.34)), (int(s * 0.50), int(s * 0.66))], fill=(40, 55, 80, 255), width=6)
    return img


def _draw_pain_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse([int(s * 0.14), int(s * 0.14), int(s * 0.86), int(s * 0.86)], fill=(235, 75, 55, 255), outline=(255, 255, 255, 255), width=6)
    pts = [
        (int(s * 0.22), int(s * 0.52)),
        (int(s * 0.36), int(s * 0.52)),
        (int(s * 0.44), int(s * 0.28)),
        (int(s * 0.55), int(s * 0.72)),
        (int(s * 0.65), int(s * 0.42)),
        (int(s * 0.78), int(s * 0.52)),
    ]
    d.line(pts, fill=(255, 255, 255, 255), width=11, joint="curve")
    return img


def _draw_reposition_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.rounded_rectangle([int(s * 0.16), int(s * 0.56), int(s * 0.84), int(s * 0.72)], radius=8, fill=(220, 235, 255, 255))
    d.rectangle([int(s * 0.16), int(s * 0.42), int(s * 0.24), int(s * 0.80)], fill=(255, 255, 255, 255))
    d.rectangle([int(s * 0.76), int(s * 0.48), int(s * 0.84), int(s * 0.80)], fill=(255, 255, 255, 255))
    d.arc([int(s * 0.30), int(s * 0.16), int(s * 0.70), int(s * 0.50)], start=190, end=350, fill=(95, 230, 255, 255), width=10)
    d.polygon([(int(s * 0.69), int(s * 0.33)), (int(s * 0.77), int(s * 0.23)), (int(s * 0.60), int(s * 0.24))], fill=(95, 230, 255, 255))
    return img


def _draw_emergency_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.polygon(
        [(int(s * 0.50), int(s * 0.10)), (int(s * 0.90), int(s * 0.86)), (int(s * 0.10), int(s * 0.86))],
        fill=(245, 45, 45, 255),
        outline=(255, 255, 255, 255),
    )
    d.line([(int(s * 0.50), int(s * 0.10)), (int(s * 0.90), int(s * 0.86)), (int(s * 0.10), int(s * 0.86)), (int(s * 0.50), int(s * 0.10))], fill=(255, 255, 255, 255), width=7)
    d.rectangle([int(s * 0.465), int(s * 0.34), int(s * 0.535), int(s * 0.62)], fill=(255, 255, 255, 255))
    d.ellipse([int(s * 0.455), int(s * 0.68), int(s * 0.545), int(s * 0.77)], fill=(255, 255, 255, 255))
    return img


def _draw_confirm_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse([int(s * 0.12), int(s * 0.12), int(s * 0.88), int(s * 0.88)], fill=(34, 185, 90, 255), outline=(255, 255, 255, 255), width=7)
    d.line([(int(s * 0.30), int(s * 0.52)), (int(s * 0.45), int(s * 0.68)), (int(s * 0.72), int(s * 0.34))], fill=(255, 255, 255, 255), width=18, joint="curve")
    return img


def _draw_cancel_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse([int(s * 0.12), int(s * 0.12), int(s * 0.88), int(s * 0.88)], fill=(115, 120, 132, 255), outline=(255, 255, 255, 255), width=7)
    d.line([(int(s * 0.32), int(s * 0.32)), (int(s * 0.68), int(s * 0.68))], fill=(255, 255, 255, 255), width=16)
    d.line([(int(s * 0.68), int(s * 0.32)), (int(s * 0.32), int(s * 0.68))], fill=(255, 255, 255, 255), width=16)
    return img


def _draw_yes_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse([int(s * 0.12), int(s * 0.12), int(s * 0.88), int(s * 0.88)], fill=(28, 175, 86, 255), outline=(255, 255, 255, 255), width=7)
    d.line([(int(s * 0.28), int(s * 0.53)), (int(s * 0.45), int(s * 0.70)), (int(s * 0.74), int(s * 0.32))], fill=(255, 255, 255, 255), width=20, joint="curve")
    return img


def _draw_no_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    d.ellipse([int(s * 0.12), int(s * 0.12), int(s * 0.88), int(s * 0.88)], fill=(210, 62, 62, 255), outline=(255, 255, 255, 255), width=7)
    d.line([(int(s * 0.30), int(s * 0.30)), (int(s * 0.70), int(s * 0.70))], fill=(255, 255, 255, 255), width=18)
    d.line([(int(s * 0.70), int(s * 0.30)), (int(s * 0.30), int(s * 0.70))], fill=(255, 255, 255, 255), width=18)
    return img


def _draw_family_icon(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size
    # Two stylized caregiver/family silhouettes + warm heart accent
    for hx, hy, r_h, body_y in ((0.35, 0.34, 0.11, 0.50), (0.65, 0.34, 0.11, 0.50)):
        d.ellipse(
            [int(s * (hx - r_h)), int(s * (hy - r_h)), int(s * (hx + r_h)), int(s * (hy + r_h))],
            fill=(255, 235, 200, 255),
            outline=(255, 255, 255, 255),
            width=4,
        )
        d.pieslice(
            [int(s * (hx - 0.19)), int(s * body_y), int(s * (hx + 0.19)), int(s * 0.94)],
            start=180,
            end=360,
            fill=(70, 175, 255, 255),
            outline=(255, 255, 255, 255),
            width=4,
        )
    # Center child/patient figure
    d.ellipse([int(s * 0.42), int(s * 0.44), int(s * 0.58), int(s * 0.60)], fill=(255, 242, 215, 255), outline=(255, 255, 255, 255), width=4)
    d.pieslice([int(s * 0.35), int(s * 0.61), int(s * 0.65), int(s * 0.96)], start=180, end=360, fill=(255, 165, 60, 255), outline=(255, 255, 255, 255), width=4)
    return img


_GENERATORS = {
    "water": _draw_water_glass,
    "meal": _draw_indian_thali,
    "washroom": _draw_washroom,
    "help": _draw_help_bell,
    "medicine": _draw_medicine_pill,
    "pain": _draw_pain_icon,
    "repositioning": _draw_reposition_icon,
    "emergency": _draw_emergency_icon,
    "yes": _draw_yes_icon,
    "no": _draw_no_icon,
    "family": _draw_family_icon,
    "confirm": _draw_confirm_icon,
    "cancel": _draw_cancel_icon,
}


def ensure_local_pictogram_assets(output_dir: Optional[Path] = None, *, size_px: int = 256) -> Dict[str, Path]:
    """Generate and persist original local PNG pictograms + LICENSE.md without online access."""
    out_dir = Path(output_dir) if output_dir is not None else PICTOGRAM_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for key, fn in _GENERATORS.items():
        p = out_dir / f"{key}.png"
        if not p.is_file():
            fn(size_px).save(p, format="PNG")
        paths[key] = p
    lic = out_dir / "LICENSE.md"
    if not lic.is_file():
        lic.write_text(
            "# NRL_ARGUS Local UI Pictograms\n\n"
            "All PNG icons in this directory (`water.png`, `meal.png`, `washroom.png`, `help.png`, "
            "`medicine.png`, `pain.png`, `repositioning.png`, `emergency.png`, `confirm.png`, `cancel.png`) "
            "are original programmatic assets generated locally for the NRL_ARGUS assistive software under "
            "the project license (CC0 / MIT compatible; zero external copyright or online runtime dependency).\n",
            encoding="utf-8",
        )
    return paths


def resolve_asset_key(label: str, *, request_type: Optional[str] = None) -> Optional[str]:
    """Map tile label or confirmation state to a local pictogram asset key."""
    if request_type == "__CONFIRM_PENDING__" or label.startswith("CONFIRM:"):
        return "confirm"
    if request_type == "__CANCEL_PENDING__" or label == "Cancel":
        return "cancel"
    return TILE_ASSET_MAP.get(label)


@lru_cache(maxsize=256)
def load_cached_pictogram_bgra(asset_key: str, target_px: int) -> Optional[np.ndarray]:
    """Load and resize a local PNG pictogram once per (asset_key, target_px)."""
    ensure_local_pictogram_assets()
    p = PICTOGRAM_DIR / f"{asset_key}.png"
    if not p.is_file():
        return None
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    sz = max(24, int(target_px))
    if img.shape[0] != sz or img.shape[1] != sz:
        img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha = np.full((sz, sz, 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    return np.ascontiguousarray(img)


def composite_bgra(canvas_bgr: np.ndarray, icon_bgra: np.ndarray, top_left_xy: Tuple[int, int]) -> None:
    """Alpha-blend a BGRA icon onto canvas_bgr cleanly within image bounds."""
    if icon_bgra is None or icon_bgra.size == 0:
        return
    ch, cw = canvas_bgr.shape[:2]
    ih, iw = icon_bgra.shape[:2]
    x0, y0 = int(top_left_xy[0]), int(top_left_xy[1])
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(cw, x0 + iw), min(ch, y0 + ih)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x0, y1 - y0
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    roi = canvas_bgr[y1:y2, x1:x2]
    src = icon_bgra[sy1:sy2, sx1:sx2]
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    blended = (1.0 - alpha) * roi.astype(np.float32) + alpha * src[:, :, :3].astype(np.float32)
    canvas_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


@lru_cache(maxsize=256)
def render_cached_hindi_strip(text: str, font_px: int, color_bgr: Tuple[int, int, int]) -> Optional[np.ndarray]:
    """Render and cache a crisp Devanagari label strip via Pillow if Noto/Lohit Hindi font is present."""
    if not text:
        return None
    fpath = _find_devanagari_font_path()
    if fpath is None:
        return None
    try:
        font = ImageFont.truetype(str(fpath), size=max(12, int(font_px)))
        dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        d0 = ImageDraw.Draw(dummy)
        bbox = d0.textbbox((0, 0), text, font=font)
        tw = max(4, (bbox[2] - bbox[0]) + 8)
        th = max(4, (bbox[3] - bbox[1]) + 8)
        strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        d = ImageDraw.Draw(strip)
        r, g, b = int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0])
        d.text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=(r, g, b, 255))
        rgba = np.asarray(strip, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    except Exception as exc:
        logger.debug("Devanagari strip fallback (%s): %s", text, exc)
        return None


def clear_ui_asset_caches() -> None:
    """Clear icon and text caches cleanly for tests or memory bounds."""
    load_cached_pictogram_bgra.cache_clear()
    render_cached_hindi_strip.cache_clear()
