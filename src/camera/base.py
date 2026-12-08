"""Abstract camera input interface without binding to a capture backend yet."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class CameraStatus(str, Enum):
    """Health state of a captured camera frame."""

    OK = "OK"
    UNAVAILABLE = "UNAVAILABLE"
    READ_FAILED = "READ_FAILED"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class CameraFrame:
    """Normalized container for a single camera frame and its capture metadata."""

    data: Optional[Any]
    width: int
    height: int
    timestamp_s: float
    frame_id: int = 0
    status: CameraStatus = CameraStatus.OK

    @property
    def is_valid(self) -> bool:
        """Return True only when the frame carries usable image data."""
        return (
            self.status == CameraStatus.OK
            and self.data is not None
            and self.width > 0
            and self.height > 0
        )


class CameraSource(ABC):
    """Abstract interface for local or simulated camera capture sources."""

    @abstractmethod
    def open(self) -> bool:
        """Open the underlying camera device or stream."""

    @abstractmethod
    def read(self) -> CameraFrame:
        """Read the next frame; must return an invalid CameraFrame on failure."""

    @abstractmethod
    def release(self) -> None:
        """Release camera resources safely."""

    @abstractmethod
    def is_opened(self) -> bool:
        """Return True when the camera source is ready to read frames."""
