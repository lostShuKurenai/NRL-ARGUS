"""Eye, iris, and head-orientation feature extraction from MediaPipe FaceLandmarker."""

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple
import numpy as np

MIN_FACE_LANDMARKS_WITH_IRIS = 478
MIN_SPAN_EPS = 1e-6

# Canonical 6-point EAR contours [outer/inner horizontal corners + upper/lower pairs].
LEFT_EYE_EAR_INDICES: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_EAR_INDICES: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)

LEFT_IRIS_INDICES: Tuple[int, ...] = (474, 475, 476, 477)
RIGHT_IRIS_INDICES: Tuple[int, ...] = (469, 470, 471, 472)


@dataclass(frozen=True)
class EyeGeometryFeatures:
    """Extracted bilateral eye, iris, and head-pose metrics for a single frame."""

    valid: bool
    left_ear: Optional[float]
    right_ear: Optional[float]
    mean_ear: Optional[float]
    iris_rel_x: Optional[float]
    iris_rel_y: Optional[float]
    head_yaw_rad: float
    head_pitch_rad: float
    partial_occlusion: bool
    confidence: float
    head_roll_rad: float = 0.0
    left_eye_px: Optional[np.ndarray] = None
    right_eye_px: Optional[np.ndarray] = None
    left_iris_px: Optional[np.ndarray] = None
    right_iris_px: Optional[np.ndarray] = None
    error: Optional[str] = None


def calculate_ear(eye_points: np.ndarray) -> Optional[float]:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered 2D eye contour landmarks."""
    pts = np.asarray(eye_points, dtype=np.float32)
    if pts.shape != (6, 2) or not np.all(np.isfinite(pts)):
        return None
    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= MIN_SPAN_EPS:
        return None
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    ear = (v1 + v2) / (2.0 * horiz)
    if not math.isfinite(ear) or ear < 0.0:
        return None
    return ear


def _extract_points_px(
    face_landmarks: Sequence[Any],
    indices: Sequence[int],
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    pts = []
    for idx in indices:
        lm = face_landmarks[idx]
        x, y = float(lm.x), float(lm.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        pts.append([x * width, y * height])
    return np.array(pts, dtype=np.float32)


def _iris_relative_position(
    eye_px: np.ndarray,
    iris_px: np.ndarray,
) -> Optional[Tuple[float, float]]:
    """Compute head-roll-aligned iris center in eye-corner coordinates."""
    # Order horizontal outer/inner eye corners by image X so +u always points image-right
    if float(eye_px[0, 0]) <= float(eye_px[3, 0]):
        p_lo, p_hi = eye_px[0], eye_px[3]
    else:
        p_lo, p_hi = eye_px[3], eye_px[0]

    dx = float(p_hi[0] - p_lo[0])
    dy = float(p_hi[1] - p_lo[1])
    canthal_span = math.hypot(dx, dy)

    top_y = float((eye_px[1, 1] + eye_px[2, 1]) * 0.5)
    bot_y = float((eye_px[4, 1] + eye_px[5, 1]) * 0.5)
    span_y = abs(bot_y - top_y)

    if canthal_span <= MIN_SPAN_EPS or span_y <= MIN_SPAN_EPS:
        return None

    # Orthogonal unit frame aligned with the canthal axis: +u = image right, +v = image down
    ux, uy = dx / canthal_span, dy / canthal_span
    vx, vy = -uy, ux

    cx = float(np.mean(iris_px[:, 0]))
    cy = float(np.mean(iris_px[:, 1]))
    mid_x = 0.5 * float(p_lo[0] + p_hi[0])
    mid_y = 0.5 * float(p_lo[1] + p_hi[1])
    ox, oy = cx - mid_x, cy - mid_y

    rel_x = 0.5 + (ox * ux + oy * uy) / canthal_span
    # Anchor vertical ratio to rigid rotated canthal axis normalized by canthal span
    # so upper/lower eyelid droop and small head roll do not cancel vertical signal.
    rel_y = 0.5 + (ox * vx + oy * vy) / (0.40 * canthal_span)
    if not (math.isfinite(rel_x) and math.isfinite(rel_y)):
        return None
    return rel_x, rel_y


def _head_angles_from_matrix(matrix: Optional[np.ndarray]) -> Tuple[float, float, float]:
    """Extract approximate yaw, pitch, roll (radians) from a 4x4 transformation matrix."""
    if matrix is None:
        return 0.0, 0.0, 0.0
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return 0.0, 0.0, 0.0
    r = mat[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return float(yaw), float(pitch), float(roll)


def extract_eye_geometry(
    face_landmarks: Optional[Sequence[Any]],
    *,
    image_width: int = 640,
    image_height: int = 480,
    transform_matrix: Optional[np.ndarray] = None,
) -> EyeGeometryFeatures:
    """Extract bilateral EAR, iris ratios, partial-occlusion flags, and head pose."""
    if face_landmarks is None or len(face_landmarks) < MIN_FACE_LANDMARKS_WITH_IRIS:
        return EyeGeometryFeatures(
            valid=False,
            left_ear=None,
            right_ear=None,
            mean_ear=None,
            iris_rel_x=None,
            iris_rel_y=None,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=False,
            confidence=0.0,
            error="missing_or_incomplete_face_landmarks",
        )

    if image_width <= 0 or image_height <= 0:
        return EyeGeometryFeatures(
            valid=False,
            left_ear=None,
            right_ear=None,
            mean_ear=None,
            iris_rel_x=None,
            iris_rel_y=None,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=False,
            confidence=0.0,
            error="invalid_image_dimensions",
        )

    left_eye_px = _extract_points_px(face_landmarks, LEFT_EYE_EAR_INDICES, image_width, image_height)
    right_eye_px = _extract_points_px(face_landmarks, RIGHT_EYE_EAR_INDICES, image_width, image_height)
    left_iris_px = _extract_points_px(face_landmarks, LEFT_IRIS_INDICES, image_width, image_height)
    right_iris_px = _extract_points_px(face_landmarks, RIGHT_IRIS_INDICES, image_width, image_height)

    left_ear = calculate_ear(left_eye_px) if left_eye_px is not None else None
    right_ear = calculate_ear(right_eye_px) if right_eye_px is not None else None

    if left_ear is None and right_ear is None:
        return EyeGeometryFeatures(
            valid=False,
            left_ear=None,
            right_ear=None,
            mean_ear=None,
            iris_rel_x=None,
            iris_rel_y=None,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=True,
            confidence=0.0,
            error="both_eyes_occluded_or_invalid",
        )

    partial_occlusion = (left_ear is None) != (right_ear is None)
    if left_ear is not None and right_ear is not None:
        mean_ear = 0.5 * (left_ear + right_ear)
        if abs(left_ear - right_ear) > 0.20:
            partial_occlusion = True
    else:
        mean_ear = left_ear if left_ear is not None else right_ear

    rel_positions = []
    if left_eye_px is not None and left_iris_px is not None:
        lp = _iris_relative_position(left_eye_px, left_iris_px)
        if lp is not None:
            rel_positions.append(lp)
    if right_eye_px is not None and right_iris_px is not None:
        rp = _iris_relative_position(right_eye_px, right_iris_px)
        if rp is not None:
            rel_positions.append(rp)

    if rel_positions:
        iris_rel_x = float(sum(p[0] for p in rel_positions) / len(rel_positions))
        iris_rel_y = float(sum(p[1] for p in rel_positions) / len(rel_positions))
    else:
        iris_rel_x = None
        iris_rel_y = None

    yaw, pitch, roll = _head_angles_from_matrix(transform_matrix)
    confidence = 0.65 if partial_occlusion else 0.90
    if iris_rel_x is None:
        confidence = min(confidence, 0.50)

    return EyeGeometryFeatures(
        valid=True,
        left_ear=left_ear,
        right_ear=right_ear,
        mean_ear=mean_ear,
        iris_rel_x=iris_rel_x,
        iris_rel_y=iris_rel_y,
        head_yaw_rad=yaw,
        head_pitch_rad=pitch,
        head_roll_rad=roll,
        partial_occlusion=partial_occlusion,
        confidence=confidence,
        left_eye_px=left_eye_px,
        right_eye_px=right_eye_px,
        left_iris_px=left_iris_px,
        right_iris_px=right_iris_px,
    )
