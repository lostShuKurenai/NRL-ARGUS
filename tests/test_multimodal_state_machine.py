"""Unit tests for P4 multimodal state machine, communication mode, and safety invariants."""

import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus
from src.control import CommandPacket, WheelchairCommand
from src.eye import BlinkEvent, EyeMetrics, EyeState
from src.fusion import (
    CaregiverCommunicator,
    CommunicationIntent,
    FusionConfig,
    MultimodalInput,
    MultimodalSafetyStateMachine,
    SafetyFusionEngine,
    StateMachineConfig,
    SystemState,
)
from src.gaze import GazeDirection, GazeEstimate
from src.hand import HandGestureLabel, HandPrediction
from src.hardware import DryRunMotorDriver


def _frame(ts: float) -> CameraFrame:
    return CameraFrame(
        data=np.zeros((480, 640, 3), dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=1,
        status=CameraStatus.OK,
    )


class TestMultimodalStateMachineAndSafety(unittest.TestCase):
    """Covers arming, temporal confirmation, conflicts, E-STOP, faults, and comm mode."""

    def setUp(self) -> None:
        self.sm = MultimodalSafetyStateMachine(
            StateMachineConfig(
                temporal_confirmation_s=0.25,
                stale_input_timeout_s=0.50,
                allow_gaze_only_navigation=False,
            )
        )

    def test_default_disarmed_and_stop(self) -> None:
        self.assertEqual(self.sm.state, SystemState.DISARMED)
        ts = 10.0
        inp = MultimodalInput(
            frame=_frame(ts),
            hand=HandPrediction(HandGestureLabel.POINT_UP, 0.95, ts),
            timestamp_s=ts,
        )
        dec = self.sm.step(inp, now_s=ts)
        self.assertEqual(dec.enforced_packet.command, WheelchairCommand.STOP)
        self.assertEqual(dec.proposed_intent, WheelchairCommand.FORWARD)
        self.assertEqual(dec.state, SystemState.DISARMED)

    def test_arming_and_timestamp_temporal_confirmation(self) -> None:
        self.assertTrue(self.sm.arm())
        self.assertEqual(self.sm.state, SystemState.ARMED)

        hand_up = HandPrediction(HandGestureLabel.POINT_UP, 0.92, 10.0)
        d1 = self.sm.step(MultimodalInput(frame=_frame(10.0), hand=hand_up, timestamp_s=10.0), now_s=10.0)
        self.assertEqual(d1.enforced_packet.command, WheelchairCommand.STOP)
        self.assertEqual(d1.reason, "awaiting_temporal_confirmation")

        # Still < 0.25s
        hand_up2 = HandPrediction(HandGestureLabel.POINT_UP, 0.92, 10.15)
        d2 = self.sm.step(MultimodalInput(frame=_frame(10.15), hand=hand_up2, timestamp_s=10.15), now_s=10.15)
        self.assertEqual(d2.enforced_packet.command, WheelchairCommand.STOP)

        # >= 0.25s -> confirmed FORWARD
        hand_up3 = HandPrediction(HandGestureLabel.POINT_UP, 0.92, 10.26)
        d3 = self.sm.step(MultimodalInput(frame=_frame(10.26), hand=hand_up3, timestamp_s=10.26), now_s=10.26)
        self.assertEqual(d3.enforced_packet.command, WheelchairCommand.FORWARD)

        # Loss of tracking immediately cancels movement authorization
        no_hand = HandPrediction(HandGestureLabel.NO_HAND, 0.0, 10.30, hand_detected=False)
        d_loss = self.sm.step(
            MultimodalInput(frame=_frame(10.30), hand=no_hand, timestamp_s=10.30),
            now_s=10.30,
        )
        self.assertEqual(d_loss.enforced_packet.command, WheelchairCommand.STOP)
        self.assertFalse(d_loss.availability.hand_available)

    def test_gaze_alone_blocked_normal_blinks_ignored_and_conflicts_stop(self) -> None:
        self.sm.arm()
        ts = 20.0
        eye_normal_blink = EyeMetrics(EyeState.OPEN, BlinkEvent.SINGLE_BLINK, 0.30, 0.95, ts)
        gaze_left = GazeEstimate(GazeDirection.LEFT, 0.95, ts)

        # Gaze alone + normal blink must stay STOP by default
        d_gaze = self.sm.step(
            MultimodalInput(frame=_frame(ts), eye=eye_normal_blink, gaze=gaze_left, timestamp_s=ts),
            now_s=ts,
        )
        self.assertEqual(d_gaze.enforced_packet.command, WheelchairCommand.STOP)
        self.assertEqual(d_gaze.reason, "gaze_alone_not_authorized")

        # Conflicting hand RIGHT vs gaze LEFT -> STOP
        hand_right = HandPrediction(HandGestureLabel.POINT_RIGHT, 0.95, ts)
        d_conf = self.sm.step(
            MultimodalInput(
                frame=_frame(ts),
                hand=hand_right,
                eye=eye_normal_blink,
                gaze=gaze_left,
                timestamp_s=ts,
            ),
            now_s=ts,
        )
        self.assertEqual(d_conf.enforced_packet.command, WheelchairCommand.STOP)
        self.assertEqual(d_conf.reason, "conflicting_inputs")

    def test_emergency_stop_latch_and_fault_no_auto_resume(self) -> None:
        self.sm.arm()
        ts = 30.0
        fist = HandPrediction(HandGestureLabel.CLOSED_FIST, 0.95, ts)
        d_estop = self.sm.step(
            MultimodalInput(frame=_frame(ts), hand=fist, timestamp_s=ts),
            now_s=ts,
        )
        self.assertEqual(d_estop.state, SystemState.EMERGENCY_STOP)
        self.assertEqual(d_estop.enforced_packet.command, WheelchairCommand.STOP)
        self.assertTrue(d_estop.enforced_packet.emergency_stop)

        # Reset returns strictly to DISARMED + STOP
        reset_pkt = self.sm.reset_emergency_stop(now_s=ts + 0.1)
        self.assertEqual(self.sm.state, SystemState.DISARMED)
        self.assertEqual(reset_pkt.command, WheelchairCommand.STOP)

        # Stale/missing camera -> FAULT; subsequent valid frame must NOT auto-resume
        d_fault = self.sm.step(MultimodalInput(frame=None, timestamp_s=ts + 0.2), now_s=ts + 0.2)
        self.assertEqual(d_fault.state, SystemState.FAULT)
        self.assertEqual(d_fault.enforced_packet.command, WheelchairCommand.STOP)

        d_after = self.sm.step(
            MultimodalInput(
                frame=_frame(ts + 0.3),
                hand=HandPrediction(HandGestureLabel.POINT_UP, 0.95, ts + 0.3),
                timestamp_s=ts + 0.3,
            ),
            now_s=ts + 0.3,
        )
        self.assertEqual(d_after.state, SystemState.FAULT)
        self.assertEqual(d_after.enforced_packet.command, WheelchairCommand.STOP)

        self.assertTrue(self.sm.clear_fault(now_s=ts + 0.4))
        self.assertEqual(self.sm.state, SystemState.DISARMED)

    def test_communication_mode_isolation_and_caregiver_events(self) -> None:
        self.assertTrue(self.sm.enter_communication_mode())
        self.assertEqual(self.sm.state, SystemState.COMMUNICATION)

        ts = 40.0
        d_comm = self.sm.step(
            MultimodalInput(
                frame=_frame(ts),
                hand=HandPrediction(HandGestureLabel.POINT_UP, 0.99, ts),
                timestamp_s=ts,
            ),
            now_s=ts,
        )
        self.assertEqual(d_comm.enforced_packet.command, WheelchairCommand.STOP)
        self.assertEqual(d_comm.proposed_intent, WheelchairCommand.STOP)

        comm = CaregiverCommunicator()
        comm.select(CommunicationIntent.MEDICINE)
        self.assertIsNone(comm.active_alert)
        evt = comm.confirm(now_s=ts)
        self.assertIsNotNone(evt)
        self.assertEqual(comm.active_alert.intent, CommunicationIntent.MEDICINE)

        comm.select(CommunicationIntent.CLEAR_ALERT)
        comm.confirm(now_s=ts + 1.0)
        self.assertIsNone(comm.active_alert)

    def test_versioned_fusion_mappings_and_safe_shutdown(self) -> None:
        ts = 50.0
        legacy_fusion = SafetyFusionEngine(FusionConfig(hand_mapping_version="legacy"))
        v2_fusion = SafetyFusionEngine(FusionConfig(hand_mapping_version="v2"))

        up_v2 = HandPrediction(HandGestureLabel.POINT_UP, 0.90, ts)
        up_leg = HandPrediction(HandGestureLabel.THUMB_UP, 0.90, ts)

        self.assertEqual(legacy_fusion.fuse(MultimodalInput(_frame(ts), hand=up_leg), now_s=ts).command, WheelchairCommand.FORWARD)
        self.assertEqual(legacy_fusion.fuse(MultimodalInput(_frame(ts), hand=up_v2), now_s=ts).command, WheelchairCommand.STOP)
        self.assertEqual(v2_fusion.fuse(MultimodalInput(_frame(ts), hand=up_v2), now_s=ts).command, WheelchairCommand.FORWARD)
        self.assertEqual(v2_fusion.fuse(MultimodalInput(_frame(ts), hand=up_leg), now_s=ts).command, WheelchairCommand.STOP)

        driver = DryRunMotorDriver()
        driver.close()
        self.assertTrue(driver.closed)
        self.assertEqual(driver.current_command, WheelchairCommand.STOP)

    def test_multimodal_runner_dry_run_stop_lock_blocks_movement_packet(self) -> None:
        from scripts.run_multimodal import resolve_dry_run_motor_packet

        ts = 60.0
        fwd_pkt = CommandPacket(
            command=WheelchairCommand.FORWARD,
            reason="hand_gesture",
            confidence=0.95,
            timestamp_s=ts,
            source="state_machine",
        )
        locked = resolve_dry_run_motor_packet(fwd_pkt, ts)
        self.assertEqual(locked.command, WheelchairCommand.STOP)
        self.assertTrue(locked.reason.startswith("dry_run_stop_lock:"))

        stop_pkt = CommandPacket(
            command=WheelchairCommand.STOP,
            reason="system_disarmed",
            confidence=0.0,
            timestamp_s=ts,
            source="state_machine",
        )
        self.assertEqual(resolve_dry_run_motor_packet(stop_pkt, ts), stop_pkt)


if __name__ == "__main__":
    unittest.main()
