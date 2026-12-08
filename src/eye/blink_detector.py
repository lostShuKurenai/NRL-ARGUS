"""Timestamp-based blink detector with hysteresis and personalized calibration."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence
import numpy as np

from src.eye.base import BlinkEvent, EyeMetrics, EyeState
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult


@dataclass(frozen=True)
class BlinkDetectorConfig:
    """Thresholds and wall-clock durations for eye-state & blink detection."""

    close_ear_threshold: float = 0.21
    hysteresis_margin: float = 0.03
    min_blink_duration_s: float = 0.05
    long_blink_duration_s: float = 0.70
    double_blink_window_s: float = 0.55


class TimestampBlinkDetector:
    """Tracks eye state and blink durations using real timestamps (no FPS assumptions)."""

    def __init__(self, config: Optional[BlinkDetectorConfig] = None) -> None:
        self.config = config or BlinkDetectorConfig()
        self.close_threshold = float(self.config.close_ear_threshold)
        self.open_threshold = self.close_threshold + float(self.config.hysteresis_margin)

        self._state: EyeState = EyeState.UNKNOWN
        self._closed_since_s: Optional[float] = None
        self._long_blink_fired: bool = False
        self._last_normal_blink_end_s: Optional[float] = None
        self._last_blink_duration_s: float = 0.0

        self.single_blink_count: int = 0
        self.double_blink_count: int = 0
        self.long_blink_count: int = 0

    @property
    def current_state(self) -> EyeState:
        return self._state

    @property
    def last_blink_duration_s(self) -> float:
        return self._last_blink_duration_s

    def calibrate_ear_baseline(self, open_ear_samples: Sequence[float]) -> float:
        """Personalize close/open EAR thresholds from resting open-eye samples."""
        valid = [float(x) for x in open_ear_samples if math.isfinite(x) and 0.12 <= x <= 0.60]
        if len(valid) < 10:
            return self.close_threshold
        mean_ear = float(np.mean(valid))
        std_ear = max(float(np.std(valid)), 0.01)
        self.close_threshold = max(0.14, min(0.28, mean_ear - 2.5 * std_ear))
        self.open_threshold = self.close_threshold + float(self.config.hysteresis_margin)
        return self.close_threshold

    def reset_ongoing_closure(self) -> None:
        """Clear partial closure state on face loss without emitting false blink events."""
        self._closed_since_s = None
        self._long_blink_fired = False
        self._state = EyeState.UNKNOWN

    def update_from_ear(
        self,
        ear: Optional[float],
        timestamp_s: float,
        *,
        face_detected: bool = True,
        confidence: float = 1.0,
    ) -> EyeMetrics:
        """Update blink state machine using an explicit monotonic timestamp."""
        if not face_detected or ear is None or not math.isfinite(ear):
            self.reset_ongoing_closure()
            return EyeMetrics(
                state=EyeState.UNKNOWN,
                blink_event=BlinkEvent.NONE,
                ear=None,
                confidence=0.0,
                timestamp_s=timestamp_s,
                face_detected=face_detected,
                valid=False,
            )

        event = BlinkEvent.NONE
        if self._state != EyeState.CLOSED:
            if ear < self.close_threshold:
                self._state = EyeState.CLOSED
                self._closed_since_s = timestamp_s
                self._long_blink_fired = False
            else:
                self._state = EyeState.OPEN
        else:
            # Currently CLOSED: stay closed until EAR rises past open_threshold (hysteresis).
            closed_dur = max(
                0.0,
                timestamp_s - (self._closed_since_s if self._closed_since_s is not None else timestamp_s),
            )
            if ear >= self.open_threshold:
                self._last_blink_duration_s = closed_dur
                self._closed_since_s = None
                self._state = EyeState.OPEN

                if closed_dur >= self.config.long_blink_duration_s:
                    if not self._long_blink_fired:
                        self.long_blink_count += 1
                        event = BlinkEvent.LONG_BLINK
                    self._long_blink_fired = False
                    self._last_normal_blink_end_s = None
                elif closed_dur >= self.config.min_blink_duration_s:
                    self._long_blink_fired = False
                    if (
                        self._last_normal_blink_end_s is not None
                        and (timestamp_s - self._last_normal_blink_end_s) <= self.config.double_blink_window_s
                    ):
                        self.double_blink_count += 1
                        self.single_blink_count = max(0, self.single_blink_count - 1)
                        event = BlinkEvent.DOUBLE_BLINK
                        self._last_normal_blink_end_s = None
                    else:
                        self.single_blink_count += 1
                        event = BlinkEvent.SINGLE_BLINK
                        self._last_normal_blink_end_s = timestamp_s
            else:
                # Still closed: emit LONG_BLINK immediately once duration threshold is reached.
                self._last_blink_duration_s = closed_dur
                if closed_dur >= self.config.long_blink_duration_s and not self._long_blink_fired:
                    self._long_blink_fired = True
                    self.long_blink_count += 1
                    event = BlinkEvent.LONG_BLINK
                    self._last_normal_blink_end_s = None

        return EyeMetrics(
            state=self._state,
            blink_event=event,
            ear=float(ear),
            confidence=float(confidence),
            timestamp_s=timestamp_s,
            face_detected=True,
            valid=True,
        )

    def update_from_face_result(
        self,
        face_result: Optional[FaceLandmarkResult],
        timestamp_s: float,
    ) -> EyeMetrics:
        """Convenience adapter from FaceLandmarkResult."""
        if face_result is None or not face_result.valid or not face_result.face_detected:
            return self.update_from_ear(
                None,
                timestamp_s,
                face_detected=False if face_result is None else face_result.face_detected,
                confidence=0.0,
            )
        geom = face_result.eye_geometry
        if geom is None:
            return self.update_from_ear(None, timestamp_s, face_detected=True, confidence=0.0)
        return self.update_from_ear(
            geom.mean_ear,
            timestamp_s,
            face_detected=True,
            confidence=geom.confidence,
        )
