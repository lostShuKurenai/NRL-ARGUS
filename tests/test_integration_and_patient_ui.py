"""Regression tests for eye cursor smoother, patient UI, IoT loop, hand-only sim, and GazeNet wrapper."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.run_multimodal import resolve_dry_run_motor_packet
from src.camera import CameraFrame, CameraStatus
from src.control import WheelchairCommand
from src.eye import EyeState, MediaPipeFaceLandmarker
from src.fusion import MultimodalSafetyStateMachine, StateMachineConfig, SystemState
from src.gaze import (
    GazeCalibrationProfile,
    GazeInferenceConfig,
    GazeInferenceEngine,
    assess_calibration_quality,
)
from src.gaze.gaze_net import ARGUSGazeNet, ARGUSGazeNetConfig, save_gazenet_checkpoint
from src.gaze.screen_calibration import GazeCursorSmoother
from src.hand import HandGestureLabel, HandPrediction
from src.hardware import DryRunMotorDriver
from src.iot import CaregiverDashboardServer, LocalIoTStateStore
from src.iot.patient_ui import (
    PatientCommunicationController,
    render_patient_communication_screen,
)
from src.sim import DifferentialDriveSimulator, SimulatorConfig, step_hand_only_simulator
from tests.test_eye_and_gaze import _mock_face_landmarks


def _cam_frame(ts: float) -> CameraFrame:
    return CameraFrame(
        data=np.full((480, 640, 3), 120, dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=1,
        status=CameraStatus.OK,
    )


class TestPatientUICursorSimAndGazeNetIntegration(unittest.TestCase):
    """Covers Tasks B, C, D, E, and F end-to-end without webcam or physical motors."""

    def test_cursor_smoother_blink_hold_vs_tracking_loss_and_quality_assessment(self) -> None:
        sm = GazeCursorSmoother(blink_hold_max_s=0.45)
        pos, st = sm.update((0.40, 0.50), face_detected=True, eyes_open=True, now_s=1.0)
        self.assertEqual(st, "ACTIVE")
        self.assertIsNotNone(pos)

        # Brief natural blink (<0.45s) holds position without resetting
        pos_blink, st_blink = sm.update(None, face_detected=True, eyes_open=False, now_s=1.15)
        self.assertEqual(st_blink, "BLINK_HOLD")
        self.assertEqual(pos_blink, pos)

        # Prolonged closure (>=0.45s) or face loss triggers TRACKING_LOST
        pos_lost, st_lost = sm.update(None, face_detected=True, eyes_open=False, now_s=1.65)
        self.assertEqual(st_lost, "TRACKING_LOST")
        self.assertIsNone(pos_lost)

        narrow = GazeCalibrationProfile(
            is_calibrated=True, center_x=0.48, img_left_threshold_x=0.466, img_right_threshold_x=0.494
        )
        self.assertEqual(assess_calibration_quality(narrow)["quality_grade"], "NARROW")

    def test_patient_ui_end_to_end_iot_ack_tts_duplicate_and_blink_safety(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0, duplicate_window_s=10.0)
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        spoken = []
        try:
            store.record_heartbeat({"device_id": "patient_ui", "seq": 1, "actual_motor_command": "STOP"})
            ctrl = PatientCommunicationController(
                dwell_seconds=1.5,
                dashboard_url=srv.url,
                enable_tts=True,
                tts_fn=lambda txt: spoken.append(txt) or True,
            )
            self.assertEqual([b.label for b in ctrl.buttons], [
                "Water", "Meal", "Washroom", "Medicine request",
                "Assistance", "Repositioning", "Emergency help", "Cancel",
            ])

            water_btn = ctrl.buttons[0]
            water_xy = (0.5 * (water_btn.x1 + water_btn.x2), 0.5 * (water_btn.y1 + water_btn.y2))
            cancel_btn = ctrl.buttons[7]
            cancel_xy = (0.5 * (cancel_btn.x1 + cancel_btn.x2), 0.5 * (cancel_btn.y1 + cancel_btn.y2))

            # Natural blink must not advance dwell or trigger request
            ctrl.step_cursor(water_xy, tracking_state="ACTIVE", dt_s=0.8)
            ctrl.step_cursor(water_xy, tracking_state="BLINK_HOLD", dt_s=0.9)
            self.assertIsNone(ctrl.pending_confirmation)

            # Tracking loss cancels dwell progress cleanly
            ctrl.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.1)
            self.assertEqual(ctrl.dwell_elapsed_s, 0.0)

            # Complete 1.5s dwell -> enters pending confirmation; Cancel tile clears it
            ctrl.step_cursor(water_xy, tracking_state="ACTIVE", dt_s=0.1)
            ctrl.step_cursor(water_xy, tracking_state="ACTIVE", dt_s=1.5)
            self.assertEqual(ctrl.pending_confirmation, "Water")
            ctrl.step_cursor(cancel_xy, tracking_state="ACTIVE", dt_s=0.1)
            ctrl.step_cursor(cancel_xy, tracking_state="ACTIVE", dt_s=1.5)
            self.assertIsNone(ctrl.pending_confirmation)

            # Two-step selection + confirmation sends over HTTP to Caregiver Dashboard
            ctrl.trigger_button("Meal")
            ctrl.trigger_button("Meal")
            self.assertIsNotNone(ctrl.active_request_id)
            self.assertEqual(ctrl.active_request_status, "PENDING")

            # Duplicate active Meal request is prevented cleanly
            ctrl.trigger_button("Meal")
            ctrl.trigger_button("Meal")
            self.assertIn("Duplicate prevented", ctrl.caregiver_feedback)

            # Caregiver acknowledges on dashboard -> patient polls and sees ACKNOWLEDGED + TTS
            store.acknowledge_request(ctrl.active_request_id, acknowledged_by="nurse_ui")
            ctrl.poll_caregiver_feedback(now_s=100.0)
            self.assertEqual(ctrl.active_request_status, "ACKNOWLEDGED")
            self.assertTrue(any("acknowledged Meal" in s for s in spoken))

            img = render_patient_communication_screen(ctrl, width=1200, height=900, cursor_xy=water_xy)
            self.assertEqual(img.shape, (900, 1200, 3))
        finally:
            srv.stop()

    def test_hand_only_simulator_all_mappings_and_no_gaze_dependency(self) -> None:
        sm = MultimodalSafetyStateMachine(StateMachineConfig(temporal_confirmation_s=0.25))
        sim = DifferentialDriveSimulator(SimulatorConfig(), start_x_m=4.0, start_y_m=4.0)
        driver = DryRunMotorDriver()
        self.assertTrue(sm.arm())

        # Verify all 7 hand gesture mappings without any gaze calibration or eye input
        mappings = [
            (HandGestureLabel.POINT_UP, WheelchairCommand.FORWARD),
            (HandGestureLabel.POINT_DOWN, WheelchairCommand.BACKWARD),
            (HandGestureLabel.POINT_LEFT, WheelchairCommand.LEFT),
            (HandGestureLabel.POINT_RIGHT, WheelchairCommand.RIGHT),
            (HandGestureLabel.OPEN_PALM, WheelchairCommand.STOP),
            (HandGestureLabel.OTHER_HAND, WheelchairCommand.STOP),
            (HandGestureLabel.UNKNOWN, WheelchairCommand.STOP),
        ]
        t = 10.0
        for label, expected_cmd in mappings:
            t += 0.5
            # Step 1 starts dwell; Step 2 (+0.30s) confirms
            step_hand_only_simulator(
                sm, sim, frame=_cam_frame(t),
                hand_prediction=HandPrediction(label, 0.95, t),
                hand_model_available=True, dt_s=0.05, now_s=t,
            )
            t += 0.30
            dec, s_state = step_hand_only_simulator(
                sm, sim, frame=_cam_frame(t),
                hand_prediction=HandPrediction(label, 0.95, t),
                hand_model_available=True, dt_s=0.05, now_s=t,
            )
            driver.send_command(resolve_dry_run_motor_packet(dec.enforced_packet, t))
            self.assertEqual(dec.enforced_packet.command, expected_cmd)
            self.assertEqual(s_state.active_command, expected_cmd)
            self.assertEqual(driver.current_command, WheelchairCommand.STOP)

        # CLOSED_FIST latches software E-STOP
        t += 0.1
        dec_fist, s_fist = step_hand_only_simulator(
            sm, sim, frame=_cam_frame(t),
            hand_prediction=HandPrediction(HandGestureLabel.CLOSED_FIST, 0.95, t),
            hand_model_available=True, dt_s=0.05, now_s=t,
        )
        self.assertEqual(dec_fist.state, SystemState.EMERGENCY_STOP)
        self.assertTrue(s_fist.emergency_stop)
        self.assertEqual(s_fist.active_command, WheelchairCommand.STOP)
        driver.close()

    def test_gaze_inference_engine_pytorch_and_safe_fallback(self) -> None:
        # Missing checkpoint falls back safely to geometric baseline
        eng_fb = GazeInferenceEngine(
            GazeInferenceConfig(backend="pytorch", checkpoint_path=Path("models/gaze_net/missing.pt"))
        )
        self.assertTrue(eng_fb.initialize())
        self.assertEqual(eng_fb.active_backend, "geometric")
        self.assertTrue(eng_fb.fallback_active)

        # Valid PyTorch checkpoint runs shared crop preprocessing + forward inference
        from src.eye import extract_eye_geometry
        from src.eye.mediapipe_face_landmarker import FaceLandmarkResult

        raw_lms = _mock_face_landmarks(iris_x_offset=0.01)
        geom = extract_eye_geometry(raw_lms, image_width=640, image_height=480)
        face_res = FaceLandmarkResult(
            face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "gazenet.pt"
            save_gazenet_checkpoint(ckpt, model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")), epoch=1)
            eng_pt = GazeInferenceEngine(GazeInferenceConfig(backend="pytorch", checkpoint_path=ckpt))
            self.assertTrue(eng_pt.initialize())
            self.assertEqual(eng_pt.active_backend, "pytorch")
            self.assertFalse(eng_pt.fallback_active)
            out = eng_pt.predict(
                np.full((480, 640, 3), 120, dtype=np.uint8),
                face_res,
                eye_state=EyeState.OPEN,
                timestamp_s=1.0,
                raw_face_landmarks=raw_lms,
            )
            self.assertTrue(out.valid)
            self.assertEqual(out.backend_used, "pytorch")
            self.assertIsNotNone(out.yaw_rad)
            self.assertIsNotNone(out.pitch_rad)


if __name__ == "__main__":
    unittest.main()
