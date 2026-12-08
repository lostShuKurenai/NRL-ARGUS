"""Multimodal fusion engine translating vision predictions into safe commands."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Optional

from src.camera.base import CameraFrame
from src.control.commands import (
    CommandPacket,
    WheelchairCommand,
    is_valid_confidence,
)
from src.eye.base import BlinkEvent, EyeMetrics, EyeState
from src.gaze.base import GazeDirection, GazeEstimate
from src.hand.base import HandGestureLabel, HandPrediction


@dataclass(frozen=True)
class MultimodalInput:
    """Bundle of synchronized modality outputs for a single decision step."""

    frame: Optional[CameraFrame] = None
    hand: Optional[HandPrediction] = None
    eye: Optional[EyeMetrics] = None
    gaze: Optional[GazeEstimate] = None
    timestamp_s: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class FusionConfig:
    """Thresholds and safe priority policies for multimodal fusion."""

    min_hand_confidence: float = 0.75
    min_eye_confidence: float = 0.70
    min_gaze_confidence: float = 0.75
    max_frame_age_s: float = 0.5
    enable_gaze_steering: bool = True
    emergency_stop_on_long_blink: bool = True
    emergency_stop_on_closed_fist: bool = True
    hand_mapping_version: str = "unified"


_HAND_TO_COMMAND_LEGACY = {
    HandGestureLabel.OPEN_PALM: WheelchairCommand.STOP,
    HandGestureLabel.CLOSED_FIST: WheelchairCommand.STOP,
    HandGestureLabel.THUMB_UP: WheelchairCommand.FORWARD,
    HandGestureLabel.THUMB_DOWN: WheelchairCommand.BACKWARD,
    HandGestureLabel.POINT_LEFT: WheelchairCommand.LEFT,
    HandGestureLabel.POINT_RIGHT: WheelchairCommand.RIGHT,
}

_HAND_TO_COMMAND_V2 = {
    HandGestureLabel.OPEN_PALM: WheelchairCommand.STOP,
    HandGestureLabel.CLOSED_FIST: WheelchairCommand.STOP,
    HandGestureLabel.POINT_UP: WheelchairCommand.FORWARD,
    HandGestureLabel.POINT_DOWN: WheelchairCommand.BACKWARD,
    HandGestureLabel.POINT_LEFT: WheelchairCommand.LEFT,
    HandGestureLabel.POINT_RIGHT: WheelchairCommand.RIGHT,
    HandGestureLabel.OTHER_HAND: WheelchairCommand.STOP,
}

HAND_COMMAND_MAPPINGS = {
    "legacy": _HAND_TO_COMMAND_LEGACY,
    "v2": _HAND_TO_COMMAND_V2,
    "unified": {**_HAND_TO_COMMAND_LEGACY, **_HAND_TO_COMMAND_V2},
}

_GAZE_TO_COMMAND = {
    GazeDirection.LEFT: WheelchairCommand.LEFT,
    GazeDirection.RIGHT: WheelchairCommand.RIGHT,
}


class MultimodalFusionBase(ABC):
    """Abstract interface for combining hand, eye, and gaze signals."""

    @abstractmethod
    def fuse(self, inputs: MultimodalInput, now_s: Optional[float] = None) -> CommandPacket:
        """Produce a WheelchairCommand packet from multimodal observations."""


class SafetyFusionEngine(MultimodalFusionBase):
    """Safety-first fusion policy: STOP by default, on conflict, or on uncertainty."""

    def __init__(self, config: Optional[FusionConfig] = None) -> None:
        self.config = config or FusionConfig()

    @staticmethod
    def _stop(
        reason: str,
        now_s: float,
        emergency_stop: bool = False,
        confidence: float = 0.0,
    ) -> CommandPacket:
        return CommandPacket(
            command=WheelchairCommand.STOP,
            reason=reason,
            confidence=confidence,
            timestamp_s=now_s,
            emergency_stop=emergency_stop,
            source="fusion",
        )

    def _valid_eye(self, eye: Optional[EyeMetrics]) -> Optional[EyeMetrics]:
        if (
            eye is None
            or not eye.valid
            or not eye.face_detected
            or not is_valid_confidence(eye.confidence)
            or float(eye.confidence) < self.config.min_eye_confidence
        ):
            return None
        return eye

    def _hand_candidate(
        self,
        hand: Optional[HandPrediction],
    ) -> Optional[tuple[WheelchairCommand, float, bool]]:
        if (
            hand is None
            or not hand.valid
            or not hand.hand_detected
            or not is_valid_confidence(hand.confidence)
            or float(hand.confidence) < self.config.min_hand_confidence
        ):
            return None

        mapping = HAND_COMMAND_MAPPINGS.get(
            self.config.hand_mapping_version,
            HAND_COMMAND_MAPPINGS["unified"],
        )
        cmd = mapping.get(hand.gesture)
        if cmd is None:
            return None

        is_estop = (
            self.config.emergency_stop_on_closed_fist
            and hand.gesture == HandGestureLabel.CLOSED_FIST
        )
        return cmd, float(hand.confidence), is_estop

    def _gaze_candidate(
        self,
        gaze: Optional[GazeEstimate],
        eye: Optional[EyeMetrics],
    ) -> Optional[tuple[WheelchairCommand, float]]:
        if not self.config.enable_gaze_steering:
            return None

        # Eyes explicitly closed must not steer via gaze.
        if eye is not None and eye.state == EyeState.CLOSED:
            return None

        if (
            gaze is None
            or not gaze.valid
            or not is_valid_confidence(gaze.confidence)
            or float(gaze.confidence) < self.config.min_gaze_confidence
        ):
            return None

        cmd = _GAZE_TO_COMMAND.get(gaze.direction)
        if cmd is None:
            return None
        return cmd, float(gaze.confidence)

    def fuse(self, inputs: Optional[MultimodalInput], now_s: Optional[float] = None) -> CommandPacket:
        """Fuse multimodal inputs with strict fail-safe priority rules."""
        ts = time.monotonic() if now_s is None else now_s

        if inputs is None:
            return self._stop("missing_multimodal_input", ts)

        frame = inputs.frame
        if frame is None or not frame.is_valid:
            return self._stop("camera_failure", ts)

        if (ts - frame.timestamp_s) > self.config.max_frame_age_s:
            return self._stop("stale_camera_frame", ts)

        valid_eye = self._valid_eye(inputs.eye)
        if (
            self.config.emergency_stop_on_long_blink
            and valid_eye is not None
            and valid_eye.blink_event == BlinkEvent.LONG_BLINK
        ):
            return self._stop(
                "emergency_stop_long_blink",
                ts,
                emergency_stop=True,
                confidence=float(valid_eye.confidence),
            )

        hand_result = self._hand_candidate(inputs.hand)
        if hand_result is not None and hand_result[2]:
            return self._stop(
                "emergency_stop_closed_fist",
                ts,
                emergency_stop=True,
                confidence=hand_result[1],
            )

        gaze_result = self._gaze_candidate(inputs.gaze, valid_eye)

        # Safe priority rule: explicit hand STOP (e.g. open_palm) overrides gaze steering.
        if hand_result is not None and hand_result[0] == WheelchairCommand.STOP:
            return self._stop("hand_stop_priority", ts, confidence=hand_result[1])

        if hand_result is not None and gaze_result is not None:
            hand_cmd, hand_conf, _ = hand_result
            gaze_cmd, gaze_conf = gaze_result
            if hand_cmd != gaze_cmd:
                return self._stop("conflicting_inputs", ts)
            return CommandPacket(
                command=hand_cmd,
                reason="multimodal_agreement",
                confidence=min(hand_conf, gaze_conf),
                timestamp_s=ts,
                emergency_stop=False,
                source="fusion",
            )

        if hand_result is not None:
            return CommandPacket(
                command=hand_result[0],
                reason="hand_gesture",
                confidence=hand_result[1],
                timestamp_s=ts,
                emergency_stop=False,
                source="fusion",
            )

        if gaze_result is not None:
            return CommandPacket(
                command=gaze_result[0],
                reason="eye_gaze",
                confidence=gaze_result[1],
                timestamp_s=ts,
                emergency_stop=False,
                source="fusion",
            )

        return self._stop("no_confident_input", ts)
