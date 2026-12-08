"""Abstract hand gesture recognition interface (no classifier model in P2.2)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.camera.base import CameraFrame


class HandGestureLabel(str, Enum):
    """Canonical hand gesture labels and non-trainable runtime states."""

    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    POINT_UP = "point_up"
    POINT_LEFT = "point_left"
    POINT_RIGHT = "point_right"
    POINT_DOWN = "point_down"
    OTHER_HAND = "other_hand"
    # Legacy labels preserved for backward compatibility with existing fusion tests.
    THUMB_UP = "thumb_up"
    THUMB_DOWN = "thumb_down"
    # Non-trainable runtime states (never fed as zero-vector classifier inputs).
    NO_HAND = "no_hand"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HandPrediction:
    """Structured output from a hand gesture recognizer."""

    gesture: HandGestureLabel
    confidence: float
    timestamp_s: float
    hand_detected: bool = True
    valid: bool = True


class HandRecognizer(ABC):
    """Abstract interface for hand landmark extraction and gesture classification."""

    @abstractmethod
    def predict(self, frame: CameraFrame) -> Optional[HandPrediction]:
        """Infer a hand gesture from a camera frame, or None on missing input."""
