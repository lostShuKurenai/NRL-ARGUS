"""Unit tests for command representation, fusion safety rules, and fail-safe controller."""

import math
import unittest

from src.camera import CameraFrame, CameraStatus
from src.control import (
    CommandPacket,
    SafetyConfig,
    SafetyController,
    WheelchairCommand,
    parse_command,
)
from src.eye import BlinkEvent, EyeMetrics, EyeState
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.gaze import GazeDirection, GazeEstimate
from src.hand import HandGestureLabel, HandPrediction
from src.hardware import DryRunMotorDriver


def _valid_frame(ts: float = 100.0) -> CameraFrame:
    return CameraFrame(
        data="mock_frame_buffer",
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=1,
        status=CameraStatus.OK,
    )


class TestCommandRepresentation(unittest.TestCase):
    """Verify valid commands, default STOP, and invalid command rejection."""

    def test_supported_commands_and_default_stop(self) -> None:
        expected = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}
        self.assertEqual({c.value for c in WheelchairCommand}, expected)
        default_packet = CommandPacket()
        self.assertEqual(default_packet.command, WheelchairCommand.STOP)
        self.assertFalse(default_packet.is_movement)

    def test_valid_command_parsing(self) -> None:
        self.assertEqual(parse_command("forward"), WheelchairCommand.FORWARD)
        self.assertEqual(parse_command(" LEFT "), WheelchairCommand.LEFT)
        self.assertEqual(parse_command(WheelchairCommand.RIGHT), WheelchairCommand.RIGHT)

    def test_invalid_command_rejection(self) -> None:
        for bad_value in ("ACCELERATE", "", None, 123, "TURBO_LEFT"):
            with self.subTest(bad_value=bad_value):
                with self.assertRaises(ValueError):
                    parse_command(bad_value)

    def test_safety_controller_starts_in_stop_and_rejects_invalid_command(self) -> None:
        controller = SafetyController()
        self.assertEqual(controller.current_command, WheelchairCommand.STOP)
        self.assertFalse(controller.emergency_stop_active)

        bad_packet = CommandPacket(
            command="INVALID_MOVE",  # type: ignore[arg-type]
            confidence=0.99,
            timestamp_s=100.0,
        )
        out = controller.evaluate(bad_packet, camera_ok=True, now_s=100.0)
        self.assertEqual(out.command, WheelchairCommand.STOP)
        self.assertEqual(out.reason, "invalid_command")


class TestSafetyFusionAndController(unittest.TestCase):
    """Verify missing input, confidence gating, conflicts, timeouts, and E-STOP."""

    def setUp(self) -> None:
        self.ts = 100.0
        self.fusion = SafetyFusionEngine(FusionConfig())
        self.controller = SafetyController(SafetyConfig(command_timeout_s=0.5, min_confidence=0.70))

    def test_missing_or_camera_failure_inputs_result_in_stop(self) -> None:
        # Completely missing MultimodalInput
        self.assertEqual(self.fusion.fuse(None, now_s=self.ts).command, WheelchairCommand.STOP)

        # Missing frame
        out_no_frame = self.fusion.fuse(MultimodalInput(frame=None), now_s=self.ts)
        self.assertEqual(out_no_frame.command, WheelchairCommand.STOP)
        self.assertEqual(out_no_frame.reason, "camera_failure")

        # Failed camera read
        bad_frame = CameraFrame(
            data=None,
            width=640,
            height=480,
            timestamp_s=self.ts,
            status=CameraStatus.READ_FAILED,
        )
        out_bad_frame = self.fusion.fuse(MultimodalInput(frame=bad_frame), now_s=self.ts)
        self.assertEqual(out_bad_frame.command, WheelchairCommand.STOP)
        self.assertEqual(out_bad_frame.reason, "camera_failure")

        # Controller camera_ok=False overrides valid movement packet
        move_pkt = CommandPacket(
            command=WheelchairCommand.FORWARD,
            confidence=0.95,
            timestamp_s=self.ts,
        )
        vetted = self.controller.evaluate(move_pkt, camera_ok=False, now_s=self.ts)
        self.assertEqual(vetted.command, WheelchairCommand.STOP)
        self.assertEqual(vetted.reason, "camera_failure")

    def test_low_or_invalid_confidence_never_triggers_movement(self) -> None:
        for bad_conf in (0.20, 0.74, -0.5, 1.5, math.nan):
            with self.subTest(bad_conf=bad_conf):
                inputs = MultimodalInput(
                    frame=_valid_frame(self.ts),
                    hand=HandPrediction(
                        gesture=HandGestureLabel.THUMB_UP,
                        confidence=bad_conf,
                        timestamp_s=self.ts,
                    ),
                )
                out = self.fusion.fuse(inputs, now_s=self.ts)
                self.assertEqual(out.command, WheelchairCommand.STOP)

    def test_conflicting_inputs_result_in_stop(self) -> None:
        inputs = MultimodalInput(
            frame=_valid_frame(self.ts),
            hand=HandPrediction(
                gesture=HandGestureLabel.POINT_RIGHT,
                confidence=0.95,
                timestamp_s=self.ts,
            ),
            gaze=GazeEstimate(
                direction=GazeDirection.LEFT,
                confidence=0.95,
                timestamp_s=self.ts,
            ),
        )
        out = self.fusion.fuse(inputs, now_s=self.ts)
        self.assertEqual(out.command, WheelchairCommand.STOP)
        self.assertEqual(out.reason, "conflicting_inputs")

    def test_hand_stop_priority_overrides_gaze_movement(self) -> None:
        inputs = MultimodalInput(
            frame=_valid_frame(self.ts),
            hand=HandPrediction(
                gesture=HandGestureLabel.OPEN_PALM,
                confidence=0.92,
                timestamp_s=self.ts,
            ),
            gaze=GazeEstimate(
                direction=GazeDirection.LEFT,
                confidence=0.92,
                timestamp_s=self.ts,
            ),
        )
        out = self.fusion.fuse(inputs, now_s=self.ts)
        self.assertEqual(out.command, WheelchairCommand.STOP)
        self.assertEqual(out.reason, "hand_stop_priority")

    def test_agreed_or_single_confident_input_allows_movement(self) -> None:
        inputs = MultimodalInput(
            frame=_valid_frame(self.ts),
            hand=HandPrediction(
                gesture=HandGestureLabel.THUMB_UP,
                confidence=0.90,
                timestamp_s=self.ts,
            ),
            gaze=GazeEstimate(
                direction=GazeDirection.CENTER,
                confidence=0.90,
                timestamp_s=self.ts,
            ),
        )
        fused = self.fusion.fuse(inputs, now_s=self.ts)
        vetted = self.controller.evaluate(fused, camera_ok=True, now_s=self.ts)
        self.assertEqual(vetted.command, WheelchairCommand.FORWARD)

    def test_stale_commands_expire_to_stop(self) -> None:
        move_pkt = CommandPacket(
            command=WheelchairCommand.FORWARD,
            confidence=0.95,
            timestamp_s=self.ts,
        )
        active = self.controller.evaluate(move_pkt, camera_ok=True, now_s=self.ts + 0.1)
        self.assertEqual(active.command, WheelchairCommand.FORWARD)

        # Past 0.5s timeout -> expires to STOP
        expired = self.controller.check_timeout(now_s=self.ts + 0.8)
        self.assertEqual(expired.command, WheelchairCommand.STOP)
        self.assertEqual(expired.reason, "command_expired")

        # Directly evaluating an already-stale packet also yields STOP
        stale_out = self.controller.evaluate(move_pkt, camera_ok=True, now_s=self.ts + 1.0)
        self.assertEqual(stale_out.command, WheelchairCommand.STOP)
        self.assertEqual(stale_out.reason, "command_expired")

    def test_emergency_stop_overrides_all_commands_until_reset(self) -> None:
        # Trigger E-STOP via long blink in fusion
        estop_inputs = MultimodalInput(
            frame=_valid_frame(self.ts),
            hand=HandPrediction(
                gesture=HandGestureLabel.THUMB_UP,
                confidence=0.99,
                timestamp_s=self.ts,
            ),
            eye=EyeMetrics(
                state=EyeState.OPEN,
                blink_event=BlinkEvent.LONG_BLINK,
                ear=0.28,
                confidence=0.95,
                timestamp_s=self.ts,
            ),
        )
        estop_pkt = self.fusion.fuse(estop_inputs, now_s=self.ts)
        self.assertEqual(estop_pkt.command, WheelchairCommand.STOP)
        self.assertTrue(estop_pkt.emergency_stop)

        vetted = self.controller.evaluate(estop_pkt, camera_ok=True, now_s=self.ts)
        self.assertTrue(self.controller.emergency_stop_active)
        self.assertEqual(vetted.command, WheelchairCommand.STOP)

        # Subsequent high-confidence FORWARD must stay blocked while E-STOP latched
        move_pkt = CommandPacket(
            command=WheelchairCommand.FORWARD,
            confidence=0.99,
            timestamp_s=self.ts + 0.05,
        )
        blocked = self.controller.evaluate(move_pkt, camera_ok=True, now_s=self.ts + 0.05)
        self.assertEqual(blocked.command, WheelchairCommand.STOP)
        self.assertTrue(blocked.emergency_stop)

        # Reset keeps STOP as baseline, then permits valid new commands
        reset_pkt = self.controller.reset_emergency_stop(now_s=self.ts + 0.1)
        self.assertEqual(reset_pkt.command, WheelchairCommand.STOP)
        self.assertFalse(self.controller.emergency_stop_active)

    def test_dry_run_driver_records_commands_without_hardware(self) -> None:
        driver = DryRunMotorDriver()
        self.assertEqual(driver.current_command, WheelchairCommand.STOP)
        pkt = CommandPacket(command=WheelchairCommand.LEFT, confidence=0.9, timestamp_s=self.ts)
        self.assertTrue(driver.send_command(pkt))
        self.assertEqual(driver.current_command, WheelchairCommand.LEFT)
        driver.close()
        self.assertEqual(driver.current_command, WheelchairCommand.STOP)
        self.assertFalse(driver.send_command(pkt))


if __name__ == "__main__":
    unittest.main()
