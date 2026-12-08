"""Geometric directional hand gesture baseline & optional MediaPipe GestureRecognizer wrapper."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.hand.base import HandGestureLabel

DEFAULT_MP_GESTURE_TASK_PATH = Path("models/hand/gesture_recognizer.task")

# Finger landmark triplets [MCP, PIP, TIP] for index, middle, ring, pinky
_FINGER_TRIPLETS: Tuple[Tuple[int, int, int], ...] = (
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)


@dataclass(frozen=True)
class GeometricHandResult:
    """Output of zero-training geometric directional classifier."""

    label: HandGestureLabel
    confidence: float
    extended_fingers: int
    index_vector_xy: Tuple[float, float]
    reason: str


def _is_finger_extended(pts: np.ndarray, mcp: int, pip: int, tip: int) -> bool:
    wrist = pts[0, :2]
    d_tip = float(np.linalg.norm(pts[tip, :2] - wrist))
    d_pip = float(np.linalg.norm(pts[pip, :2] - wrist))
    d_mcp = float(np.linalg.norm(pts[mcp, :2] - wrist))
    return d_tip > max(d_pip * 1.06, d_mcp * 1.25)


def classify_hand_geometric_directional(
    landmarks: Any,
    *,
    image_width: int = 640,
    image_height: int = 480,
) -> GeometricHandResult:
    """Deterministic geometric classifier for 7-class assistive gestures using 21 landmarks."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return GeometricHandResult(HandGestureLabel.UNKNOWN, 0.0, 0, (0.0, 0.0), "invalid_landmarks")

    # Convert to isotropic pixel-proportional XY
    scaled = pts.copy()
    scaled[:, 0] *= float(image_width)
    scaled[:, 1] *= float(image_height)

    ext = [_is_finger_extended(scaled, m, p, t) for (m, p, t) in _FINGER_TRIPLETS]
    ext_count = sum(1 for v in ext if v)
    thumb_ext = float(np.linalg.norm(scaled[4, :2] - scaled[5, :2])) > 0.65 * float(
        np.linalg.norm(scaled[9, :2] - scaled[0, :2])
    )

    idx_vec = scaled[8, :2] - scaled[5, :2]
    norm = float(np.linalg.norm(idx_vec))
    ux, uy = (float(idx_vec[0] / norm), float(idx_vec[1] / norm)) if norm > 1e-4 else (0.0, 0.0)

    if ext_count == 0 and not thumb_ext:
        return GeometricHandResult(HandGestureLabel.CLOSED_FIST, 0.85, 0, (ux, uy), "all_fingers_curled")

    if ext_count >= 4:
        return GeometricHandResult(HandGestureLabel.OPEN_PALM, 0.85, ext_count, (ux, uy), "four_fingers_extended")

    # Single extended index finger -> classify direction cleanly in image XY
    if ext[0] and not ext[1] and not ext[2] and not ext[3] and norm > 1e-4:
        if abs(ux) >= abs(uy):
            # Unmirrored camera: user's LEFT = larger image X (+ux); user's RIGHT = smaller image X (-ux)
            lbl = HandGestureLabel.POINT_LEFT if ux > 0 else HandGestureLabel.POINT_RIGHT
        else:
            lbl = HandGestureLabel.POINT_UP if uy < 0 else HandGestureLabel.POINT_DOWN
        conf = min(0.92, 0.68 + 0.25 * abs(abs(ux) - abs(uy)))
        return GeometricHandResult(lbl, float(conf), ext_count, (ux, uy), "single_index_vector")

    return GeometricHandResult(HandGestureLabel.OTHER_HAND, 0.72, ext_count, (ux, uy), "non_command_pose")


class MediaPipeGestureRecognizerAdapter:
    """Safe optional wrapper around MediaPipe Tasks GestureRecognizer (no silent auto-promotion)."""

    def __init__(self, model_path: Path = DEFAULT_MP_GESTURE_TASK_PATH) -> None:
        self.model_path = Path(model_path)
        self._recognizer: Optional[Any] = None
        self.status_reason: str = "uninitialized"

    @property
    def available(self) -> bool:
        return self._recognizer is not None

    def initialize(self) -> bool:
        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            self.status_reason = f"task_file_missing:{self.model_path}"
            return False
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            opts = vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                num_hands=1,
            )
            self._recognizer = vision.GestureRecognizer.create_from_options(opts)
            self.status_reason = "initialized"
            return True
        except Exception as exc:
            self.status_reason = f"init_failed:{exc}"
            self._recognizer = None
            return False

    @staticmethod
    def map_builtin_category(category: str) -> HandGestureLabel:
        """Note: built-in MediaPipe gestures lack left/right/down pointing discrimination."""
        mapping: Dict[str, HandGestureLabel] = {
            "Closed_Fist": HandGestureLabel.CLOSED_FIST,
            "Open_Palm": HandGestureLabel.OPEN_PALM,
            "Pointing_Up": HandGestureLabel.POINT_UP,
        }
        return mapping.get(str(category), HandGestureLabel.OTHER_HAND)

    def close(self) -> None:
        if self._recognizer is not None:
            try:
                self._recognizer.close()
            except Exception:
                pass
            self._recognizer = None
