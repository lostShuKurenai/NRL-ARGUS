"""P4 multimodal safety state machine orchestrating DISARMED/ARMED/COMM/E-STOP/FAULT."""

from dataclasses import dataclass
from enum import Enum
import time
from typing import Optional

from src.control.commands import (
    CommandPacket,
    SafetyConfig,
    SafetyController,
    WheelchairCommand,
    is_valid_confidence,
)
from src.eye.base import BlinkEvent, EyeMetrics
from src.fusion.engine import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.gaze.base import GazeEstimate
from src.hand.base import HandGestureLabel, HandPrediction


class SystemState(str, Enum):
    """Explicit operational states for multimodal wheelchair control."""

    DISARMED = "DISARMED"
    ARMED = "ARMED"
    COMMUNICATION = "COMMUNICATION"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    FAULT = "FAULT"


@dataclass(frozen=True)
class ModalityAvailability:
    """Tracks availability separately from confidence scores."""

    camera_available: bool
    hand_available: bool
    eye_available: bool
    gaze_available: bool


@dataclass(frozen=True)
class StateMachineConfig:
    """Timestamp-based confirmation, timeout, and safety rules for P4 fusion."""

    temporal_confirmation_s: float = 0.25
    stale_input_timeout_s: float = 0.50
    min_hand_confidence: float = 0.75
    min_eye_confidence: float = 0.70
    min_gaze_confidence: float = 0.75
    allow_gaze_only_navigation: bool = False
    allow_simulation_backward: bool = True
    hardware_mode: bool = False


@dataclass(frozen=True)
class FusionDecision:
    """Complete decision output from one P4 multimodal fusion cycle."""

    state: SystemState
    availability: ModalityAvailability
    proposed_intent: WheelchairCommand
    enforced_packet: CommandPacket
    reason: str
    hand_confidence: float
    eye_confidence: float
    gaze_confidence: float


class MultimodalSafetyStateMachine:
    """Fail-safe multimodal fusion state machine wrapped around SafetyFusionEngine."""

    def __init__(
        self,
        config: Optional[StateMachineConfig] = None,
        *,
        safety_controller: Optional[SafetyController] = None,
    ) -> None:
        self.config = config or StateMachineConfig()
        self._state: SystemState = SystemState.DISARMED
        self._fault_reason: Optional[str] = None
        self._candidate_cmd: Optional[WheelchairCommand] = None
        self._candidate_since_s: Optional[float] = None

        self._fusion = SafetyFusionEngine(
            FusionConfig(
                min_hand_confidence=self.config.min_hand_confidence,
                min_eye_confidence=self.config.min_eye_confidence,
                min_gaze_confidence=self.config.min_gaze_confidence,
                max_frame_age_s=self.config.stale_input_timeout_s,
                enable_gaze_steering=True,
                emergency_stop_on_long_blink=True,
                emergency_stop_on_closed_fist=True,
                hand_mapping_version="unified",
            )
        )
        self._controller = safety_controller or SafetyController(
            SafetyConfig(
                command_timeout_s=self.config.stale_input_timeout_s,
                max_frame_age_s=self.config.stale_input_timeout_s,
                min_confidence=min(self.config.min_hand_confidence, self.config.min_gaze_confidence),
            )
        )

    @property
    def state(self) -> SystemState:
        return self._state

    @property
    def fault_reason(self) -> Optional[str]:
        return self._fault_reason

    @property
    def controller(self) -> SafetyController:
        return self._controller

    def _reset_confirmation(self) -> None:
        self._candidate_cmd = None
        self._candidate_since_s = None

    def arm(self) -> bool:
        """Explicitly arm navigation from DISARMED state only."""
        if self._state != SystemState.DISARMED:
            return False
        self._state = SystemState.ARMED
        self._reset_confirmation()
        return True

    def disarm(self) -> bool:
        """Disarm active navigation cleanly into DISARMED + STOP."""
        if self._state in (SystemState.EMERGENCY_STOP, SystemState.FAULT):
            return False
        self._state = SystemState.DISARMED
        self._reset_confirmation()
        self._controller.evaluate(None, camera_ok=True)
        return True

    def enter_communication_mode(self) -> bool:
        """Enter COMMUNICATION mode (forces STOP); blocked during E-STOP/FAULT."""
        if self._state in (SystemState.EMERGENCY_STOP, SystemState.FAULT):
            return False
        self._state = SystemState.COMMUNICATION
        self._reset_confirmation()
        self._controller.evaluate(None, camera_ok=True)
        return True

    def exit_communication_mode(self) -> bool:
        """Exit COMMUNICATION mode safely to DISARMED."""
        if self._state != SystemState.COMMUNICATION:
            return False
        self._state = SystemState.DISARMED
        self._reset_confirmation()
        return True

    def trigger_emergency_stop(self, reason: str = "manual_estop", now_s: Optional[float] = None) -> CommandPacket:
        """Latch EMERGENCY_STOP until explicit reset."""
        ts = time.monotonic() if now_s is None else now_s
        self._state = SystemState.EMERGENCY_STOP
        self._reset_confirmation()
        return self._controller.trigger_emergency_stop(reason, now_s=ts)

    def reset_emergency_stop(self, now_s: Optional[float] = None) -> CommandPacket:
        """Reset EMERGENCY_STOP strictly to DISARMED + STOP (never directly to movement)."""
        ts = time.monotonic() if now_s is None else now_s
        pkt = self._controller.reset_emergency_stop(now_s=ts)
        if self._state == SystemState.EMERGENCY_STOP:
            self._state = SystemState.DISARMED
        self._reset_confirmation()
        return pkt

    def trigger_fault(self, reason: str, now_s: Optional[float] = None) -> CommandPacket:
        """Transition into FAULT -> STOP; requires explicit clear_fault()."""
        ts = time.monotonic() if now_s is None else now_s
        self._state = SystemState.FAULT
        self._fault_reason = reason
        self._reset_confirmation()
        return self._controller.evaluate(None, camera_ok=False, now_s=ts)

    def clear_fault(self, now_s: Optional[float] = None) -> bool:
        """Clear FAULT strictly back to DISARMED + STOP (no automatic resumption)."""
        if self._state != SystemState.FAULT:
            return False
        ts = time.monotonic() if now_s is None else now_s
        self._fault_reason = None
        self._state = SystemState.DISARMED
        self._reset_confirmation()
        self._controller.evaluate(None, camera_ok=True, now_s=ts)
        return True

    @staticmethod
    def _compute_availability(
        inputs: Optional[MultimodalInput],
        *,
        hand_model_available: bool,
        eye_available: bool,
        gaze_calibrated: bool,
        now_s: float,
        max_age_s: float,
    ) -> ModalityAvailability:
        if inputs is None or inputs.frame is None or not inputs.frame.is_valid:
            return ModalityAvailability(False, False, False, False)
        if (now_s - inputs.frame.timestamp_s) > max_age_s:
            return ModalityAvailability(False, False, False, False)

        hand_ok = (
            hand_model_available
            and inputs.hand is not None
            and inputs.hand.valid
            and inputs.hand.hand_detected
            and (now_s - inputs.hand.timestamp_s) <= max_age_s
        )
        eye_ok = (
            eye_available
            and inputs.eye is not None
            and inputs.eye.valid
            and inputs.eye.face_detected
            and (now_s - inputs.eye.timestamp_s) <= max_age_s
        )
        gaze_ok = (
            eye_ok
            and gaze_calibrated
            and inputs.gaze is not None
            and inputs.gaze.valid
            and (now_s - inputs.gaze.timestamp_s) <= max_age_s
        )
        return ModalityAvailability(True, hand_ok, eye_ok, gaze_ok)

    def step(
        self,
        inputs: Optional[MultimodalInput],
        *,
        hand_model_available: bool = True,
        eye_available: bool = True,
        gaze_calibrated: bool = True,
        now_s: Optional[float] = None,
    ) -> FusionDecision:
        """Advance one multimodal fusion step and emit a safety-vetted CommandPacket."""
        ts = time.monotonic() if now_s is None else now_s
        avail = self._compute_availability(
            inputs,
            hand_model_available=hand_model_available,
            eye_available=eye_available,
            gaze_calibrated=gaze_calibrated,
            now_s=ts,
            max_age_s=self.config.stale_input_timeout_s,
        )
        hand_conf = (
            float(inputs.hand.confidence)
            if inputs and inputs.hand and is_valid_confidence(inputs.hand.confidence)
            else 0.0
        )
        eye_conf = (
            float(inputs.eye.confidence)
            if inputs and inputs.eye and is_valid_confidence(inputs.eye.confidence)
            else 0.0
        )
        gaze_conf = (
            float(inputs.gaze.confidence)
            if inputs and inputs.gaze and is_valid_confidence(inputs.gaze.confidence)
            else 0.0
        )

        # Latching states override everything immediately.
        if self._state == SystemState.EMERGENCY_STOP:
            pkt = self._controller.evaluate(None, camera_ok=avail.camera_available, now_s=ts)
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                "emergency_stop_latched", hand_conf, eye_conf, gaze_conf,
            )

        if self._state == SystemState.FAULT:
            self._reset_confirmation()
            pkt = self._controller.evaluate(None, camera_ok=False, now_s=ts)
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                self._fault_reason or "system_fault_latched", hand_conf, eye_conf, gaze_conf,
            )

        # Camera failure enters FAULT (requires explicit clear_fault, no auto-resume).
        if not avail.camera_available:
            pkt = self.trigger_fault("camera_unavailable_or_stale", now_s=ts)
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                "camera_unavailable_or_stale", hand_conf, eye_conf, gaze_conf,
            )

        # Filter out stale/unavailable modality inputs before calling SafetyFusionEngine.
        clean_hand: Optional[HandPrediction] = inputs.hand if avail.hand_available else None
        clean_eye: Optional[EyeMetrics] = inputs.eye if avail.eye_available else None
        clean_gaze: Optional[GazeEstimate] = inputs.gaze if avail.gaze_available else None

        # Check emergency triggers even in DISARMED or COMMUNICATION states.
        fused = self._fusion.fuse(
            MultimodalInput(
                frame=inputs.frame,
                hand=clean_hand,
                eye=clean_eye,
                gaze=clean_gaze,
                timestamp_s=ts,
            ),
            now_s=ts,
        )
        if fused.emergency_stop:
            pkt = self.trigger_emergency_stop(fused.reason, now_s=ts)
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                fused.reason, hand_conf, eye_conf, gaze_conf,
            )

        if self._state == SystemState.COMMUNICATION:
            self._reset_confirmation()
            pkt = self._controller.evaluate(
                CommandPacket(
                    command=WheelchairCommand.STOP,
                    reason="communication_mode_stop",
                    confidence=1.0,
                    timestamp_s=ts,
                    source="state_machine",
                ),
                camera_ok=True,
                now_s=ts,
            )
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                "communication_mode_active", hand_conf, eye_conf, gaze_conf,
            )

        # Gaze alone does not authorize movement unless explicitly configured.
        proposed_cmd = fused.command
        proposed_reason = fused.reason
        if (
            proposed_cmd != WheelchairCommand.STOP
            and proposed_reason == "eye_gaze"
            and not self.config.allow_gaze_only_navigation
        ):
            proposed_cmd = WheelchairCommand.STOP
            proposed_reason = "gaze_alone_not_authorized"

        # BACKWARD remains simulation-only.
        if (
            proposed_cmd == WheelchairCommand.BACKWARD
            and (self.config.hardware_mode or not self.config.allow_simulation_backward)
        ):
            proposed_cmd = WheelchairCommand.STOP
            proposed_reason = "backward_simulation_only"

        if self._state != SystemState.ARMED:
            self._reset_confirmation()
            pkt = self._controller.evaluate(
                CommandPacket(
                    command=WheelchairCommand.STOP,
                    reason="system_disarmed",
                    confidence=0.0,
                    timestamp_s=ts,
                    source="state_machine",
                ),
                camera_ok=True,
                now_s=ts,
            )
            return FusionDecision(
                self._state, avail, proposed_cmd, pkt,
                "system_disarmed", hand_conf, eye_conf, gaze_conf,
            )

        # ARMED state: loss of hand tracking when no valid hand cancels movement immediately.
        if proposed_cmd == WheelchairCommand.STOP:
            self._reset_confirmation()
            pkt = self._controller.evaluate(
                CommandPacket(
                    command=WheelchairCommand.STOP,
                    reason=proposed_reason,
                    confidence=fused.confidence,
                    timestamp_s=ts,
                    source="state_machine",
                ),
                camera_ok=True,
                now_s=ts,
            )
            return FusionDecision(
                self._state, avail, WheelchairCommand.STOP, pkt,
                proposed_reason, hand_conf, eye_conf, gaze_conf,
            )

        # Timestamp-based temporal confirmation before releasing movement intent.
        if self._candidate_cmd != proposed_cmd:
            self._candidate_cmd = proposed_cmd
            self._candidate_since_s = ts
            pkt = self._controller.evaluate(
                CommandPacket(
                    command=WheelchairCommand.STOP,
                    reason="awaiting_temporal_confirmation",
                    confidence=0.0,
                    timestamp_s=ts,
                    source="state_machine",
                ),
                camera_ok=True,
                now_s=ts,
            )
            return FusionDecision(
                self._state, avail, proposed_cmd, pkt,
                "awaiting_temporal_confirmation", hand_conf, eye_conf, gaze_conf,
            )

        held_s = ts - (self._candidate_since_s if self._candidate_since_s is not None else ts)
        if held_s < self.config.temporal_confirmation_s:
            pkt = self._controller.evaluate(
                CommandPacket(
                    command=WheelchairCommand.STOP,
                    reason="awaiting_temporal_confirmation",
                    confidence=0.0,
                    timestamp_s=ts,
                    source="state_machine",
                ),
                camera_ok=True,
                now_s=ts,
            )
            return FusionDecision(
                self._state, avail, proposed_cmd, pkt,
                "awaiting_temporal_confirmation", hand_conf, eye_conf, gaze_conf,
            )

        confirmed_pkt = CommandPacket(
            command=proposed_cmd,
            reason=proposed_reason,
            confidence=fused.confidence,
            timestamp_s=ts,
            emergency_stop=False,
            source="state_machine",
        )
        pkt = self._controller.evaluate(confirmed_pkt, camera_ok=True, now_s=ts)
        return FusionDecision(
            self._state, avail, proposed_cmd, pkt,
            pkt.reason, hand_conf, eye_conf, gaze_conf,
        )
