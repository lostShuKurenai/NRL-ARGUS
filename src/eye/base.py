"""Abstract eye-state and blink tracking interface (no model implementation in P0)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.camera.base import CameraFrame


class EyeState(str, Enum):
    """Discrete eye openness state."""

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class BlinkEvent(str, Enum):
    """Temporal blink events recognized across consecutive frames."""

    NONE = "none"
    SINGLE_BLINK = "single_blink"
    DOUBLE_BLINK = "double_blink"
    LONG_BLINK = "long_blink"


@dataclass(frozen=True)
class EyeMetrics:
    """Structured eye-state and blink output for a single frame."""

    state: EyeState
    blink_event: BlinkEvent
    ear: Optional[float]
    confidence: float
    timestamp_s: float
    face_detected: bool = True
    valid: bool = True


class EyeTracker(ABC):
    """Abstract interface for eye landmark tracking and blink state machines."""

    @abstractmethod
    def update(self, frame: CameraFrame) -> Optional[EyeMetrics]:
        """Process a camera frame and return eye metrics, or None if unavailable."""
