"""Shared OpenCV resizable preview window and crisp HUD overlay helpers."""

from dataclasses import dataclass
import re
import subprocess
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_PREVIEW_WIDTH = 1200
DEFAULT_PREVIEW_HEIGHT = 900


def detect_screen_size() -> Optional[Tuple[int, int]]:
    """Best-effort detection of active display dimensions on Linux without heavy deps."""
    for cmd in (["xrandr", "--current"], ["kscreen-doctor", "-o"]):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                continue
            # Match current mode e.g. "1920x1080+" or "1920x1080*" or "1920x1080@"
            match = re.search(r"(\d{3,5})x(\d{3,5})(?=[*+@])", proc.stdout)
            if match:
                w, h = int(match.group(1)), int(match.group(2))
                if w >= 320 and h >= 240:
                    return w, h
        except Exception:
            continue
    return None


def compute_display_size(
    frame_width: int,
    frame_height: int,
    *,
    preferred_width: int = DEFAULT_PREVIEW_WIDTH,
    preferred_height: int = DEFAULT_PREVIEW_HEIGHT,
    screen_size: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Compute an aspect-ratio-preserving preview size constrained to the display."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Invalid frame dimensions: {frame_width}x{frame_height}")

    max_w = preferred_width
    max_h = preferred_height
    if screen_size is not None:
        sw, sh = screen_size
        if sw > 0 and sh > 0:
            max_w = min(max_w, max(320, int(sw * 0.88)))
            max_h = min(max_h, max(240, int(sh * 0.86)))

    scale = min(max_w / float(frame_width), max_h / float(frame_height))
    out_w = max(frame_width, int(round(frame_width * scale)))
    out_h = max(frame_height, int(round(frame_height * scale)))
    return out_w, out_h


def create_resizable_window(
    window_title: str,
    frame_width: int = 640,
    frame_height: int = 480,
    *,
    preferred_width: int = DEFAULT_PREVIEW_WIDTH,
    preferred_height: int = DEFAULT_PREVIEW_HEIGHT,
) -> Tuple[int, int]:
    """Create a resizable WINDOW_NORMAL preview window preserving aspect ratio."""
    screen = detect_screen_size()
    disp_w, disp_h = compute_display_size(
        frame_width,
        frame_height,
        preferred_width=preferred_width,
        preferred_height=preferred_height,
        screen_size=screen,
    )
    flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(window_title, flags)
    cv2.resizeWindow(window_title, disp_w, disp_h)
    return disp_w, disp_h


def resize_preserving_aspect(
    bgr_image: np.ndarray,
    display_size: Tuple[int, int],
) -> np.ndarray:
    """Scale the 640x480 camera frame cleanly to display_size without distortion."""
    disp_w, disp_h = display_size
    h, w = bgr_image.shape[:2]
    if (w, h) == (disp_w, disp_h):
        return bgr_image.copy()
    return cv2.resize(bgr_image, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)


def draw_hud_panels(
    canvas: np.ndarray,
    *,
    header_lines: Sequence[Tuple[str, Tuple[int, int, int]]] = (),
    footer_lines: Sequence[Tuple[str, Tuple[int, int, int]]] = (),
    badge_text: Optional[str] = None,
    badge_color: Tuple[int, int, int] = (40, 160, 40),
) -> np.ndarray:
    """Draw semi-transparent top/bottom HUD banners with crisp scaled typography."""
    h, w = canvas.shape[:2]
    font_scale = max(0.55, min(0.85, w / 1500.0))
    line_step = max(24, int(round(32 * (w / 1200.0))))
    thickness = 2 if w >= 900 else 1

    if header_lines:
        panel_h = len(header_lines) * line_step + 18
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, min(h, panel_h)), (18, 18, 22), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
        cv2.line(canvas, (0, min(h - 1, panel_h)), (w, min(h - 1, panel_h)), (70, 190, 140), 1)
        for idx, (text, color) in enumerate(header_lines):
            y = 28 + idx * line_step
            cv2.putText(
                canvas,
                text,
                (16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    if badge_text:
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad_x, pad_y = 14, 10
        x2 = w - 16
        x1 = max(16, x2 - tw - 2 * pad_x)
        y1 = 14
        y2 = y1 + th + 2 * pad_y
        cv2.rectangle(canvas, (x1, y1), (x2, y2), badge_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 245, 245), 1)
        cv2.putText(
            canvas,
            badge_text,
            (x1 + pad_x, y2 - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    if footer_lines:
        panel_h = len(footer_lines) * line_step + 16
        y_top = max(0, h - panel_h)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, y_top), (w, h), (18, 18, 22), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
        cv2.line(canvas, (0, y_top), (w, y_top), (70, 190, 140), 1)
        for idx, (text, color) in enumerate(footer_lines):
            y = y_top + 28 + idx * line_step
            cv2.putText(
                canvas,
                text,
                (16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    return canvas


def is_exit_key(key_code: int) -> bool:
    """Return True for Q, q, or ESC."""
    return key_code in (ord("q"), ord("Q"), 27)


@dataclass(frozen=True)
class DisplayViewportTransform:
    """Single shared coordinate mapping for calibration targets, UI tiles, cursor, and hit-tests."""

    canvas_width: int
    canvas_height: int
    window_width: int
    window_height: int
    viewport_x: int = 0
    viewport_y: int = 0
    viewport_width: int = 0
    viewport_height: int = 0

    def __post_init__(self) -> None:
        cw = max(1, int(self.canvas_width))
        ch = max(1, int(self.canvas_height))
        ww = max(1, int(self.window_width))
        wh = max(1, int(self.window_height))
        object.__setattr__(self, "canvas_width", cw)
        object.__setattr__(self, "canvas_height", ch)
        object.__setattr__(self, "window_width", ww)
        object.__setattr__(self, "window_height", wh)
        if self.viewport_width <= 0 or self.viewport_height <= 0:
            # Map letterboxed/aspect-locked window area when window aspect differs from canvas aspect
            scale = min(ww / float(cw), wh / float(ch))
            vw = max(1, int(round(cw * scale)))
            vh = max(1, int(round(ch * scale)))
            vx = max(0, (ww - vw) // 2)
            vy = max(0, (wh - vh) // 2)
            object.__setattr__(self, "viewport_x", vx)
            object.__setattr__(self, "viewport_y", vy)
            object.__setattr__(self, "viewport_width", vw)
            object.__setattr__(self, "viewport_height", vh)

    @property
    def aspect_ratio(self) -> float:
        return round(self.canvas_width / float(max(1, self.canvas_height)), 4)

    def norm_to_canvas_px(self, x_norm: float, y_norm: float) -> Tuple[int, int]:
        """Convert normalized [0, 1] coordinates into framebuffer pixel coordinates."""
        xn = max(0.0, min(1.0, float(x_norm)))
        yn = max(0.0, min(1.0, float(y_norm)))
        px = int(round(xn * (self.canvas_width - 1)))
        py = int(round(yn * (self.canvas_height - 1)))
        return px, py

    def norm_rect_to_canvas_px(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> Tuple[int, int, int, int]:
        """Convert normalized [0, 1] box into (x1_px, y1_px, x2_px, y2_px) in canvas pixels."""
        px1 = int(round(max(0.0, min(1.0, float(x1))) * self.canvas_width))
        py1 = int(round(max(0.0, min(1.0, float(y1))) * self.canvas_height))
        px2 = int(round(max(0.0, min(1.0, float(x2))) * self.canvas_width))
        py2 = int(round(max(0.0, min(1.0, float(y2))) * self.canvas_height))
        return px1, py1, px2, py2

    def window_px_to_norm(self, win_x_px: float, win_y_px: float) -> Tuple[float, float]:
        """Convert OpenCV mouse event coordinates inside potentially resized/HiDPI window to [0, 1]."""
        nx = (float(win_x_px) - self.viewport_x) / float(max(1, self.viewport_width))
        ny = (float(win_y_px) - self.viewport_y) / float(max(1, self.viewport_height))
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))


def query_active_window_size(
    window_title: str,
    fallback_width: int,
    fallback_height: int,
) -> Tuple[int, int]:
    """Safely query current OpenCV window image rectangle dimensions, falling back cleanly."""
    try:
        _, _, rw, rh = cv2.getWindowImageRect(window_title)
        if rw >= 160 and rh >= 120:
            return int(rw), int(rh)
    except Exception:
        pass
    return int(fallback_width), int(fallback_height)
