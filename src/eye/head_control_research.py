"""Research-only head & facial gesture diagnostic extractor (NOT integrated into mobility).

Safety Notice:
- MOBILITY_INTEGRATION_ALLOWED = False
- EYE_CLOSURE_ARMING_ALLOWED = False (eye closure occurs naturally and during medical events)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from src.eye.mediapipe_face_landmarker import FaceLandmarkResult

MOBILITY_INTEGRATION_ALLOWED = False
EYE_CLOSURE_ARMING_ALLOWED = False


class HeadControlCue(str, Enum):
    """Diagnostic-only head & facial cue labels."""

    NEUTRAL = "NEUTRAL"
    CHIN_UP = "CHIN_UP"
    CHIN_DOWN = "CHIN_DOWN"
    HEAD_TILT_LEFT = "HEAD_TILT_LEFT"
    HEAD_TILT_RIGHT = "HEAD_TILT_RIGHT"
    OPEN_MOUTH = "OPEN_MOUTH"
    EYES_CLOSED_2S = "EYES_CLOSED_2S"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class HeadControlDiagnostic:
    """Research diagnostic output (never authorizes wheelchair movement or arming)."""

    cue: HeadControlCue
    head_pitch_rad: float
    head_roll_rad: float
    mouth_aspect_ratio: float
    avg_ear: float
    eyes_closed_duration_s: float
    can_control_mobility: bool = False
    can_arm_or_unlock: bool = False
    note: str = "RESEARCH_ONLY_DIAGNOSTIC"


def _lm_xy(lm: Any) -> Tuple[float, float]:
    if hasattr(lm, "x") and hasattr(lm, "y"):
        return float(lm.x), float(lm.y)
    return float(lm[0]), float(lm[1])


def compute_mouth_aspect_ratio(raw_landmarks: Optional[Sequence[Any]]) -> float:
    """Estimate vertical-to-horizontal mouth aperture ratio from MediaPipe 468/478 face landmarks."""
    if raw_landmarks is None or len(raw_landmarks) <= 308:
        return 0.0
    try:
        u = _lm_xy(raw_landmarks[13])
        l = _lm_xy(raw_landmarks[14])
        lc = _lm_xy(raw_landmarks[78])
        rc = _lm_xy(raw_landmarks[308])
    except (TypeError, IndexError, ValueError):
        return 0.0
    vert = math.hypot(u[0] - l[0], u[1] - l[1])
    horiz = math.hypot(lc[0] - rc[0], lc[1] - rc[1])
    if not math.isfinite(vert) or not math.isfinite(horiz) or horiz < 1e-4:
        return 0.0
    return round(vert / horiz, 4)


class HeadControlResearchExtractor:
    """Diagnostic-only head pose, open-mouth, and sustained eye-closure tracker."""

    def __init__(
        self,
        *,
        chin_up_pitch_rad: float = 0.22,
        chin_down_pitch_rad: float = -0.22,
        tilt_roll_rad: float = 0.20,
        mouth_open_ratio: float = 0.35,
        eye_closed_ear_thresh: float = 0.17,
        eye_closed_hold_s: float = 2.0,
    ) -> None:
        self.chin_up_pitch_rad = float(chin_up_pitch_rad)
        self.chin_down_pitch_rad = float(chin_down_pitch_rad)
        self.tilt_roll_rad = float(tilt_roll_rad)
        self.mouth_open_ratio = float(mouth_open_ratio)
        self.eye_closed_ear_thresh = float(eye_closed_ear_thresh)
        self.eye_closed_hold_s = max(0.5, float(eye_closed_hold_s))
        self._eyes_closed_since_s: Optional[float] = None

    def reset(self) -> None:
        self._eyes_closed_since_s = None

    def extract(
        self,
        face_result: Optional[FaceLandmarkResult],
        *,
        raw_landmarks: Optional[Sequence[Tuple[float, float, float]]] = None,
        now_s: float = 0.0,
    ) -> HeadControlDiagnostic:
        if face_result is None or not face_result.valid or not face_result.face_detected or face_result.eye_geometry is None:
            self._eyes_closed_since_s = None
            return HeadControlDiagnostic(
                cue=HeadControlCue.UNAVAILABLE,
                head_pitch_rad=0.0,
                head_roll_rad=0.0,
                mouth_aspect_ratio=0.0,
                avg_ear=0.0,
                eyes_closed_duration_s=0.0,
            )

        geom = face_result.eye_geometry
        pitch = float(getattr(geom, "head_pitch_rad", 0.0))
        roll = float(getattr(geom, "head_roll_rad", 0.0))
        raw_ear = getattr(geom, "mean_ear", None)
        if raw_ear is None:
            raw_ear = getattr(geom, "avg_ear", 0.25)
        ear = float(raw_ear)
        mar = compute_mouth_aspect_ratio(raw_landmarks)

        closed_dur = 0.0
        if ear < self.eye_closed_ear_thresh:
            if self._eyes_closed_since_s is None:
                self._eyes_closed_since_s = float(now_s)
            closed_dur = max(0.0, float(now_s) - self._eyes_closed_since_s)
        else:
            self._eyes_closed_since_s = None

        cue = HeadControlCue.NEUTRAL
        if closed_dur >= self.eye_closed_hold_s:
            cue = HeadControlCue.EYES_CLOSED_2S
        elif mar >= self.mouth_open_ratio:
            cue = HeadControlCue.OPEN_MOUTH
        elif pitch >= self.chin_up_pitch_rad:
            cue = HeadControlCue.CHIN_UP
        elif pitch <= self.chin_down_pitch_rad:
            cue = HeadControlCue.CHIN_DOWN
        elif roll >= self.tilt_roll_rad:
            cue = HeadControlCue.HEAD_TILT_RIGHT
        elif roll <= -self.tilt_roll_rad:
            cue = HeadControlCue.HEAD_TILT_LEFT

        return HeadControlDiagnostic(
            cue=cue,
            head_pitch_rad=round(pitch, 4),
            head_roll_rad=round(roll, 4),
            mouth_aspect_ratio=mar,
            avg_ear=round(ear, 4),
            eyes_closed_duration_s=round(closed_dur, 3),
            can_control_mobility=False,
            can_arm_or_unlock=False,
            note="RESEARCH_ONLY_DIAGNOSTIC (eye closure never arms or unlocks mobility)",
        )
