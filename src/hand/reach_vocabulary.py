"""Experimental ARGUS Reach P16 hand gesture vocabulary (strictly separate from Hand V2).

Proposed Reach vocabulary:
- Index finger up -> FORWARD (simulation-only)
- V sign -> BACKWARD / Reverse (simulation-only)
- Thumb pointing left -> LEFT (simulation-only)
- Thumb pointing right -> RIGHT (simulation-only)
- Open palm -> Normal STOP
- Closed fist -> Latched EMERGENCY STOP
- Three fingers held >= 2.0s -> Simulated unlock REQUEST only (never bypasses E-STOP or safety locks)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.control.commands import WheelchairCommand
from src.hand.motion_v4 import mirror_correct_landmarks

DEFAULT_REACH_VOCAB_PATH = Path("configs/gesture_vocabulary_p16_reach.json")


class ReachExperimentalGesture(str, Enum):
    """Separate experimental P16 Reach gesture classes."""

    INDEX_UP = "INDEX_UP"
    V_SIGN = "V_SIGN"
    THUMB_LEFT = "THUMB_LEFT"
    THUMB_RIGHT = "THUMB_RIGHT"
    OPEN_PALM = "OPEN_PALM"
    CLOSED_FIST = "CLOSED_FIST"
    THREE_FINGERS_HOLD = "THREE_FINGERS_HOLD"
    OTHER_HAND = "OTHER_HAND"
    UNKNOWN = "UNKNOWN"
    NO_HAND = "NO_HAND"


REACH_COMMAND_MAP: Dict[ReachExperimentalGesture, WheelchairCommand] = {
    ReachExperimentalGesture.INDEX_UP: WheelchairCommand.FORWARD,
    ReachExperimentalGesture.V_SIGN: WheelchairCommand.BACKWARD,
    ReachExperimentalGesture.THUMB_LEFT: WheelchairCommand.LEFT,
    ReachExperimentalGesture.THUMB_RIGHT: WheelchairCommand.RIGHT,
    ReachExperimentalGesture.OPEN_PALM: WheelchairCommand.STOP,
    ReachExperimentalGesture.CLOSED_FIST: WheelchairCommand.STOP,
    ReachExperimentalGesture.THREE_FINGERS_HOLD: WheelchairCommand.STOP,
    ReachExperimentalGesture.OTHER_HAND: WheelchairCommand.STOP,
    ReachExperimentalGesture.UNKNOWN: WheelchairCommand.STOP,
    ReachExperimentalGesture.NO_HAND: WheelchairCommand.STOP,
}


@dataclass(frozen=True)
class ReachExperimentalDecision:
    """Output of experimental P16 Reach geometry recognizer + unlock-hold tracker."""

    vocabulary_name: str
    gesture: ReachExperimentalGesture
    command: WheelchairCommand
    confidence: float
    emergency_stop: bool
    unlock_requested: bool
    unlock_hold_progress: float
    reason: str


def load_reach_experimental_vocabulary(path: Path = DEFAULT_REACH_VOCAB_PATH) -> Dict[str, Any]:
    """Load experimental P16 Reach gesture specification."""
    from src.runtime.paths import resolve_config_path

    return json.loads(resolve_config_path(path).read_text(encoding="utf-8"))


def _finger_extended(pts: np.ndarray, mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
    wrist = pts[0, :2]
    d_tip = float(np.linalg.norm(pts[tip_idx, :2] - wrist))
    d_pip = float(np.linalg.norm(pts[pip_idx, :2] - wrist))
    d_mcp = float(np.linalg.norm(pts[mcp_idx, :2] - wrist))
    return d_tip > max(d_pip * 1.08, d_mcp * 1.18)


def classify_reach_experimental_geometry(
    landmarks: Optional[np.ndarray],
    *,
    handedness: Optional[str] = None,
    camera_mirrored: bool = False,
) -> Tuple[ReachExperimentalGesture, float, str]:
    """Classify 21x3 hand landmarks into experimental P16 Reach gestures conservatively."""
    if landmarks is None:
        return ReachExperimentalGesture.NO_HAND, 0.0, "no_landmarks"
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return ReachExperimentalGesture.UNKNOWN, 0.0, "invalid_landmarks"
    pts, _ = mirror_correct_landmarks(pts, handedness=handedness, camera_mirrored=camera_mirrored)

    palm_span = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
    if palm_span < 0.03:
        return ReachExperimentalGesture.UNKNOWN, 0.0, "degenerate_palm"

    idx_ext = _finger_extended(pts, 5, 6, 8)
    mid_ext = _finger_extended(pts, 9, 10, 12)
    ring_ext = _finger_extended(pts, 13, 14, 16)
    pinky_ext = _finger_extended(pts, 17, 18, 20)

    thumb_vec = pts[4, :2] - pts[2, :2]
    thumb_len = float(np.linalg.norm(thumb_vec))
    thumb_ext = thumb_len > (0.45 * palm_span) and float(np.linalg.norm(pts[4, :2] - pts[5, :2])) > (0.35 * palm_span)

    ext_count = int(idx_ext) + int(mid_ext) + int(ring_ext) + int(pinky_ext)
    if ext_count == 0 and not thumb_ext:
        return ReachExperimentalGesture.CLOSED_FIST, 0.90, "all_fingers_curled"
    if ext_count == 4 and thumb_ext:
        return ReachExperimentalGesture.OPEN_PALM, 0.90, "open_palm_five_fingers"
    if idx_ext and mid_ext and ring_ext and (not pinky_ext):
        return ReachExperimentalGesture.THREE_FINGERS_HOLD, 0.85, "three_fingers_extended"
    if idx_ext and mid_ext and (not ring_ext) and (not pinky_ext):
        # V sign separation check
        sep = float(np.linalg.norm(pts[8, :2] - pts[12, :2]))
        if sep > 0.25 * palm_span:
            return ReachExperimentalGesture.V_SIGN, 0.85, "v_sign_reverse"
    if idx_ext and (not mid_ext) and (not ring_ext) and (not pinky_ext):
        # Index pointing upward (image y decreases upward)
        idx_vec = pts[8, :2] - pts[5, :2]
        if idx_vec[1] < -0.35 * palm_span and abs(idx_vec[1]) > abs(idx_vec[0]):
            return ReachExperimentalGesture.INDEX_UP, 0.86, "index_finger_up"
    if thumb_ext and ext_count == 0:
        # Unmirrored optical space: +x = user left, -x = user right
        if abs(float(thumb_vec[0])) > abs(float(thumb_vec[1])) * 1.15:
            if float(thumb_vec[0]) > 0.0:
                return ReachExperimentalGesture.THUMB_LEFT, 0.84, "thumb_left"
            return ReachExperimentalGesture.THUMB_RIGHT, 0.84, "thumb_right"

    return ReachExperimentalGesture.OTHER_HAND, 0.65, "non_command_pose"


class ReachExperimentalTracker:
    """Stateful experimental P16 Reach gesture tracker enforcing 2.0s hold for unlock requests."""

    def __init__(self, *, unlock_hold_seconds: float = 2.0, camera_mirrored: bool = False) -> None:
        self.vocabulary_name = "p16_reach_experimental_vocab_v1"
        self.unlock_hold_seconds = max(0.5, float(unlock_hold_seconds))
        self.camera_mirrored = bool(camera_mirrored)
        self._unlock_started_s: Optional[float] = None

    def reset(self) -> None:
        self._unlock_started_s = None

    def step(
        self,
        landmarks: Optional[np.ndarray],
        *,
        handedness: Optional[str] = None,
        now_s: float = 0.0,
        estop_latched: bool = False,
        safety_locked: bool = False,
    ) -> ReachExperimentalDecision:
        gest, conf, reason = classify_reach_experimental_geometry(
            landmarks, handedness=handedness, camera_mirrored=self.camera_mirrored
        )
        if gest != ReachExperimentalGesture.THREE_FINGERS_HOLD:
            self._unlock_started_s = None
        if gest == ReachExperimentalGesture.CLOSED_FIST:
            return ReachExperimentalDecision(
                vocabulary_name=self.vocabulary_name,
                gesture=gest,
                command=WheelchairCommand.STOP,
                confidence=conf,
                emergency_stop=True,
                unlock_requested=False,
                unlock_hold_progress=0.0,
                reason=reason,
            )
        if estop_latched or safety_locked:
            self._unlock_started_s = None
            return ReachExperimentalDecision(
                vocabulary_name=self.vocabulary_name,
                gesture=gest,
                command=WheelchairCommand.STOP,
                confidence=conf,
                emergency_stop=estop_latched,
                unlock_requested=False,
                unlock_hold_progress=0.0,
                reason="blocked_by_estop_or_safety_lock",
            )
        if gest == ReachExperimentalGesture.THREE_FINGERS_HOLD:
            if self._unlock_started_s is None:
                self._unlock_started_s = float(now_s)
            elapsed = max(0.0, float(now_s) - self._unlock_started_s)
            prog = min(1.0, elapsed / self.unlock_hold_seconds)
            unlocked_req = elapsed >= self.unlock_hold_seconds
            return ReachExperimentalDecision(
                vocabulary_name=self.vocabulary_name,
                gesture=gest,
                command=WheelchairCommand.STOP,
                confidence=conf,
                emergency_stop=False,
                unlock_requested=unlocked_req,
                unlock_hold_progress=round(prog, 3),
                reason="simulated_unlock_requested" if unlocked_req else f"unlock_hold:{elapsed:.2f}s/{self.unlock_hold_seconds:.2f}s",
            )
        return ReachExperimentalDecision(
            vocabulary_name=self.vocabulary_name,
            gesture=gest,
            command=REACH_COMMAND_MAP.get(gest, WheelchairCommand.STOP),
            confidence=conf,
            emergency_stop=False,
            unlock_requested=False,
            unlock_hold_progress=0.0,
            reason=reason,
        )
