"""Authoritative central application state, safety enforcement, and health reporting."""

from dataclasses import asdict, dataclass
from enum import Enum
import math
import time
from typing import Any, Dict, Optional

from src.camera.base import CameraFrame
from src.control.commands import CommandPacket, WheelchairCommand
from src.eye.base import EyeMetrics, EyeState
from src.fusion.engine import MultimodalInput
from src.fusion.state_machine import (
    FusionDecision,
    MultimodalSafetyStateMachine,
    StateMachineConfig,
    SystemState,
)
from src.gaze.base import GazeEstimate
from src.hand.base import HandGestureLabel, HandPrediction
from src.hardware.base import DryRunMotorDriver, MotorDriver
from src.iot.patient_ui import PatientCommunicationController
from src.reach.supervisor import SafetyEventSupervisor
from src.sim.simulator import DifferentialDriveSimulator, SimulatorConfig, SimulatorState, step_hand_only_simulator


class AppMode(str, Enum):
    """Top-level unified application sections; defaults to stationary COMMUNICATION."""

    COMMUNICATION = "COMMUNICATION"
    MOBILITY_SIM = "MOBILITY_SIM"
    DIAGNOSTICS = "DIAGNOSTICS"


@dataclass(frozen=True)
class StartupHealthReport:
    """Structured startup health check surfaced in console & technician diagnostics."""

    camera_available: bool
    hand_model_available: bool
    gaze_model_available: bool
    gaze_backend: str
    gaze_fallback_active: bool
    calibration_quality: str
    calibration_advice: str
    dashboard_status: str
    safety_state: str
    app_mode: str
    communication_only: bool
    physical_motor_command: str = "STOP"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_valid_hand_prediction(pred: Optional[HandPrediction]) -> bool:
    """Reject missing, invalid, or NaN/inf confidence hand predictions cleanly."""
    if pred is None or not pred.valid:
        return False
    if isinstance(pred.confidence, bool) or not math.isfinite(float(pred.confidence)):
        return False
    return 0.0 <= float(pred.confidence) <= 1.0


class CentralApplicationController:
    """Single authoritative coordinator unifying communication, hand-only mobility sim, and safety."""

    def __init__(
        self,
        *,
        patient_ui: Optional[PatientCommunicationController] = None,
        simulator: Optional[DifferentialDriveSimulator] = None,
        motor_driver: Optional[MotorDriver] = None,
        communication_only: bool = False,
        temporal_confirmation_s: float = 0.25,
        stale_input_timeout_s: float = 0.50,
        supervisor: Optional[SafetyEventSupervisor] = None,
    ) -> None:
        self.communication_only = bool(communication_only)
        self.app_mode: AppMode = AppMode.COMMUNICATION
        self.driver: MotorDriver = motor_driver or DryRunMotorDriver()
        self.state_machine = MultimodalSafetyStateMachine(
            StateMachineConfig(
                temporal_confirmation_s=temporal_confirmation_s,
                stale_input_timeout_s=stale_input_timeout_s,
                allow_gaze_only_navigation=False,
            )
        )
        # Keep state machine strictly DISARMED at startup
        self.patient_ui = patient_ui or PatientCommunicationController(dwell_seconds=1.5)
        self.simulator = simulator or DifferentialDriveSimulator(SimulatorConfig())
        if supervisor is not None:
            self.supervisor = supervisor
        elif self.patient_ui.iot_store is not None and hasattr(self.patient_ui.iot_store, "supervisor"):
            self.supervisor = self.patient_ui.iot_store.supervisor
        else:
            self.supervisor = SafetyEventSupervisor()
        if self.patient_ui.iot_store is not None:
            self.patient_ui.iot_store._on_rest_eyes_resume = (
                lambda src: self.patient_ui.exit_rest_eyes(trigger="non_gaze_caregiver", source=src)
            )

        self.diagnostic_input_active: bool = False
        self.last_proposed_intent: WheelchairCommand = WheelchairCommand.STOP
        self.last_sim_state: SimulatorState = self.simulator.snapshot()
        self.last_decision: Optional[FusionDecision] = None
        self._last_monotonic_s: float = 0.0

    def _monotonic_now(self, now_s: Optional[float]) -> float:
        raw = time.monotonic() if now_s is None else float(now_s)
        if not math.isfinite(raw):
            raw = self._last_monotonic_s + 0.001
        if raw <= self._last_monotonic_s:
            raw = self._last_monotonic_s + 1e-6
        self._last_monotonic_s = raw
        return raw

    def switch_mode(self, new_mode: AppMode, *, now_s: Optional[float] = None) -> bool:
        """Switch UI sections cleanly: clears stale mobility commands and NEVER auto-arms."""
        ts = self._monotonic_now(now_s)
        if new_mode == AppMode.MOBILITY_SIM and self.communication_only:
            self.patient_ui.caregiver_feedback = "Communication-only profile active: mobility simulation disabled."
            return False

        # Disarming clears pending temporal confirmation & halts simulator immediately
        self.state_machine.disarm()
        self.simulator.step(
            WheelchairCommand.STOP,
            0.0,
            simulated_armed=False,
            emergency_stop=(self.state_machine.state == SystemState.EMERGENCY_STOP),
            mode=self.simulator.mode,
        )
        self.last_sim_state = self.simulator.snapshot()
        self.last_proposed_intent = WheelchairCommand.STOP
        self.diagnostic_input_active = False
        self.simulator.mode = "AI_HAND_ONLY"
        self.app_mode = new_mode
        if new_mode == AppMode.COMMUNICATION:
            self.patient_ui.cancel_pending()
        self._emit_physical_stop(f"mode_switch:{new_mode.value}", ts)
        return True

    def arm_mobility(self, *, now_s: Optional[float] = None) -> bool:
        """Explicitly arm simulated mobility ONLY inside MOBILITY_SIM when unlocked."""
        ts = self._monotonic_now(now_s)
        if self.communication_only or self.app_mode != AppMode.MOBILITY_SIM:
            return False
        blocked, reason = self.supervisor.is_mobility_arming_blocked()
        if not blocked and getattr(self.patient_ui, "_remote_safety_locked", False):
            blocked, reason = True, "remote_care_safety_lock"
        if blocked:
            self.state_machine.disarm()
            self._emit_physical_stop(f"arm_blocked:{reason}", ts)
            return False
        ok = self.state_machine.arm()
        self._emit_physical_stop("arm_mobility" if ok else "arm_rejected", ts)
        return ok

    def disarm_mobility(self, *, now_s: Optional[float] = None) -> bool:
        """Disarm simulated mobility strictly to DISARMED + STOP."""
        ts = self._monotonic_now(now_s)
        ok = self.state_machine.disarm()
        self.simulator.step(
            WheelchairCommand.STOP,
            0.0,
            simulated_armed=False,
            emergency_stop=(self.state_machine.state == SystemState.EMERGENCY_STOP),
            mode=self.simulator.mode,
        )
        self.last_sim_state = self.simulator.snapshot()
        self._emit_physical_stop("disarm_mobility", ts)
        return ok

    def trigger_emergency_stop(self, reason: str = "operator_estop", *, now_s: Optional[float] = None) -> CommandPacket:
        """Latch EMERGENCY_STOP immediately, halting simulated and physical STOP."""
        ts = self._monotonic_now(now_s)
        self.supervisor.trigger_estop(reason)
        pkt = self.state_machine.trigger_emergency_stop(reason, now_s=ts)
        self.simulator.step(WheelchairCommand.STOP, 0.0, simulated_armed=False, emergency_stop=True, mode=self.simulator.mode)
        self.last_sim_state = self.simulator.snapshot()
        self.last_proposed_intent = WheelchairCommand.STOP
        self._emit_physical_stop(f"estop:{reason}", ts, estop=True)
        return pkt

    def reset_emergency_stop(self, *, now_s: Optional[float] = None) -> CommandPacket:
        """Reset EMERGENCY_STOP strictly to DISARMED + STOP (blocked if urgent safety lock active)."""
        ts = self._monotonic_now(now_s)
        cleared, reason = self.supervisor.clear_estop()
        if not cleared:
            self._emit_physical_stop(f"estop_reset_blocked:{reason}", ts, estop=True)
            return CommandPacket(
                command=WheelchairCommand.STOP,
                reason=reason,
                confidence=0.0,
                timestamp_s=ts,
                emergency_stop=True,
                source="safety_supervisor_lock",
            )
        pkt = self.state_machine.reset_emergency_stop(now_s=ts)
        self.simulator.step(WheelchairCommand.STOP, 0.0, simulated_armed=False, emergency_stop=False, mode=self.simulator.mode)
        self.last_sim_state = self.simulator.snapshot()
        self._emit_physical_stop("estop_reset_disarmed", ts, estop=False)
        return pkt

    def _emit_physical_stop(self, reason: str, ts: float, *, estop: bool = False) -> CommandPacket:
        pkt = CommandPacket(
            command=WheelchairCommand.STOP,
            reason=reason,
            confidence=0.0,
            timestamp_s=ts,
            emergency_stop=estop or (self.state_machine.state == SystemState.EMERGENCY_STOP),
            source="central_safety_stop",
        )
        self.driver.send_command(pkt)
        if isinstance(self.driver, DryRunMotorDriver) and len(self.driver.history) > 120:
            self.driver.history = self.driver.history[-120:]
        return pkt

    def step(
        self,
        *,
        frame: Optional[CameraFrame],
        hand_prediction: Optional[HandPrediction] = None,
        hand_model_available: bool = False,
        eye_metrics: Optional[EyeMetrics] = None,
        gaze_estimate: Optional[GazeEstimate] = None,
        cursor_xy: Optional[tuple[float, float]] = None,
        tracking_state: str = "TRACKING_LOST",
        gaze_confidence: float = 1.0,
        dt_s: float = 0.05,
        now_s: Optional[float] = None,
        keyboard_sim_cmd: Optional[WheelchairCommand] = None,
        is_diagnostic_mouse: bool = False,
    ) -> tuple[FusionDecision, SimulatorState]:
        """Advance communication dwell & mobility simulator under strict role isolation."""
        ts = self._monotonic_now(now_s)

        # 1. Camera disconnect immediately cancels pending dwell, disarms mobility & cancels simulated movement
        if frame is None or not frame.is_valid:
            if not is_diagnostic_mouse or self.app_mode != AppMode.COMMUNICATION:
                self.patient_ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=dt_s)
            self.state_machine.disarm()
            self.simulator.step(
                WheelchairCommand.STOP,
                0.0,
                simulated_armed=False,
                emergency_stop=(self.state_machine.state == SystemState.EMERGENCY_STOP),
                mode=self.simulator.mode,
            )
        if self.app_mode == AppMode.COMMUNICATION and (is_diagnostic_mouse or (frame is not None and frame.is_valid)):
            self.patient_ui.step_cursor(cursor_xy, tracking_state=tracking_state, dt_s=dt_s,
                                        confidence=gaze_confidence, is_diagnostic_mouse=is_diagnostic_mouse)

        # 2. Sanitize hand predictions (reject NaN / Inf / out-of-range confidence)
        sanitized_hand = hand_prediction if is_valid_hand_prediction(hand_prediction) else None

        # 3. Role isolation & SafetyEventSupervisor lock: urgent alerts immediately disarm mobility.
        self.supervisor.check_escalations(now_monotonic_s=ts)
        sup_blocked, sup_reason = self.supervisor.is_mobility_arming_blocked()
        if not sup_blocked and getattr(self.patient_ui, "_remote_safety_locked", False):
            sup_blocked, sup_reason = True, "remote_care_safety_lock"
        if sup_blocked or self.communication_only or self.app_mode != AppMode.MOBILITY_SIM:
            # Outside MOBILITY_SIM or while safety-locked, mobility stays strictly DISARMED + STOP
            self.state_machine.disarm()
            mm_input = (
                MultimodalInput(frame=frame, hand=None, eye=None, gaze=None, timestamp_s=ts)
                if frame is not None
                else None
            )
            decision = self.state_machine.step(
                mm_input,
                hand_model_available=False,
                eye_available=False,
                gaze_calibrated=False,
                now_s=ts,
            )
            self.simulator.step(
                WheelchairCommand.STOP,
                0.0,
                simulated_armed=False,
                emergency_stop=(decision.state == SystemState.EMERGENCY_STOP),
                mode=self.simulator.mode,
            )
            self.last_proposed_intent = WheelchairCommand.STOP
            self.last_sim_state = self.simulator.snapshot()
            self.last_decision = decision
            self._emit_physical_stop(f"locked_or_non_mob:{sup_reason or decision.reason}", ts)
            return decision, self.last_sim_state

        # Inside MOBILITY_SIM:
        if keyboard_sim_cmd is not None:
            # Explicit clearly-labelled diagnostic keyboard mode (still requires armed or handles E-STOP)
            self.diagnostic_input_active = True
            self.simulator.mode = "KEYBOARD_DIAGNOSTIC"
            self.last_proposed_intent = keyboard_sim_cmd
            if self.state_machine.state == SystemState.EMERGENCY_STOP:
                sim_cmd = WheelchairCommand.STOP
            elif self.state_machine.state == SystemState.ARMED:
                sim_cmd = keyboard_sim_cmd
            else:
                sim_cmd = WheelchairCommand.STOP
            decision = self.state_machine.step(
                MultimodalInput(frame=frame, hand=None, eye=None, gaze=None, timestamp_s=ts) if frame is not None else None,
                hand_model_available=False,
                eye_available=False,
                gaze_calibrated=False,
                now_s=ts,
            )
            sim_state = self.simulator.step(
                sim_cmd,
                dt_s,
                simulated_armed=(self.state_machine.state == SystemState.ARMED),
                emergency_stop=(self.state_machine.state == SystemState.EMERGENCY_STOP),
                mode="KEYBOARD_DIAGNOSTIC",
            )
            self.last_sim_state = sim_state
            self.last_decision = decision
            self._emit_physical_stop("keyboard_diag_stop", ts)
            return decision, sim_state

        self.diagnostic_input_active = False
        self.simulator.mode = "AI_HAND_ONLY"
        decision, sim_state = step_hand_only_simulator(
            self.state_machine,
            self.simulator,
            frame=frame,
            hand_prediction=sanitized_hand,
            hand_model_available=hand_model_available,
            dt_s=dt_s,
            now_s=ts,
        )
        self.last_proposed_intent = decision.proposed_intent
        self.last_sim_state = sim_state
        self.last_decision = decision
        self._emit_physical_stop(f"mob_sim:{decision.reason}", ts)
        return decision, sim_state

    def shutdown(self, *, now_s: Optional[float] = None) -> None:
        ts = self._monotonic_now(now_s)
        self.disarm_mobility(now_s=ts)
        self._emit_physical_stop("shutdown", ts)
        if hasattr(self.patient_ui, "shutdown"):
            self.patient_ui.shutdown()
        self.driver.close()
