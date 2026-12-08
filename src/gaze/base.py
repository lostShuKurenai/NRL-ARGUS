"""Abstract eye-gaze estimation interface (no model implementation in P0)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.camera.base import CameraFrame


class GazeDirection(str, Enum):
    """Discrete gaze directions supported by assistive navigation."""

    CENTER = "CENTER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class GazeEstimate:
    """Structured gaze output produced from iris/eye geometry or regression."""

    direction: GazeDirection
    confidence: float
    timestamp_s: float
    rel_x: Optional[float] = None
    rel_y: Optional[float] = None
    valid: bool = True


class GazeEstimator(ABC):
    """Abstract interface for gaze estimation from a camera frame."""

    @abstractmethod
    def estimate(self, frame: CameraFrame) -> Optional[GazeEstimate]:
        """Estimate gaze direction from a camera frame, or None on missing input."""
