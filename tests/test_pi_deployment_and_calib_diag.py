"""Regression tests for Pi 4B lightweight deployment runtime and calibration diagnostics."""

from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from src.camera.base import CameraFrame, CameraSource, CameraStatus
from src.control import WheelchairCommand
from src.eye import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze import GazeCalibrationProfile, assess_calibration_quality
from src.hand import HandGestureLabel, HandPrediction
from src.runtime import LatestFrameSlot, PiDeploymentConfig, PiLightweightRuntime
from tests.test_eye_and_gaze import _mock_face_landmarks


class _MockCamera(CameraSource):
    def __init__(self, total_frames: int = 10) -> None:
        self._total = total_frames
        self._idx = 0

    def open(self) -> bool:
        return True

    def read(self) -> CameraFrame:
        self._idx += 1
        return CameraFrame(
            data=np.full((480, 640, 3), 120, dtype=np.uint8),
            width=640,
            height=480,
            timestamp_s=float(self._idx) * 0.03,
            frame_id=self._idx,
            status=CameraStatus.OK,
        )

    def is_opened(self) -> bool:
        return True

    def release(self) -> None:
        pass


class TestPiDeploymentAndCalibrationDiagnostics(unittest.TestCase):
    """Covers Tasks 1-4 software contracts without requiring ARM64 Pi hardware."""

    def test_pi4_config_enforces_dry_run_and_validates_params(self) -> None:
        cfg_path = Path("configs/pi4_deployment.json")
        self.assertTrue(cfg_path.is_file())
        cfg = PiDeploymentConfig.from_json(cfg_path)
        self.assertFalse(cfg.hardware_motors_enabled)
        self.assertTrue(cfg.allow_geometric_fallback)
        self.assertEqual(cfg.cpu_threads, 2)

    def test_latest_frame_slot_drops_stale_backlog(self) -> None:
        cam = _MockCamera()
        slot = LatestFrameSlot(cam)
        slot.start()
        import time

        time.sleep(0.05)
        latest = slot.take_latest()
        slot.stop()
        self.assertIsNotNone(latest)
        self.assertGreaterEqual(slot.dropped_stale_frames, 1)

    def test_pi_runtime_decimation_fallback_and_stop_invariant(self) -> None:
        cfg = PiDeploymentConfig(
            deployment_mode="multimodal_split",
            hand_infer_hz=10.0,
            eye_infer_hz=10.0,
            gaze_backend="onnx",
            gazenet_checkpoint_path=Path("models/gaze_net/nonexistent.onnx"),
            allow_geometric_fallback=True,
            max_metric_history=5,
        )

        raw_lms = _mock_face_landmarks(iris_x_offset=0.02)
        geom = extract_eye_geometry(raw_lms, image_width=640, image_height=480)
        face_res = FaceLandmarkResult(
            face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0
        )

        rt = PiLightweightRuntime(
            cfg,
            hand_infer_fn=lambda f: HandPrediction(HandGestureLabel.POINT_UP, 0.95, f.timestamp_s),
            face_infer_fn=lambda f: (face_res, raw_lms),
        )
        rt.state_machine.arm()
        try:
            # First step runs hand & eye; next step 20ms later is decimated (<100ms period)
            frame1 = CameraFrame(
                data=np.full((480, 640, 3), 120, dtype=np.uint8),
                width=640,
                height=480,
                timestamp_s=10.0,
                frame_id=1,
                status=CameraStatus.OK,
            )
            dec1, m1 = rt.step(frame1, hand_model_available=True, now_s=10.0)
            self.assertTrue(m1.ran_hand_infer)
            self.assertTrue(m1.ran_eye_infer)
            self.assertTrue(m1.gaze_fallback_active)
            self.assertEqual(m1.gaze_backend_used, "geometric")
            self.assertEqual(m1.physical_motor_command, WheelchairCommand.STOP)

            frame2 = CameraFrame(
                data=np.full((480, 640, 3), 120, dtype=np.uint8),
                width=640,
                height=480,
                timestamp_s=10.02,
                frame_id=2,
                status=CameraStatus.OK,
            )
            _, m2 = rt.step(frame2, hand_model_available=True, now_s=10.02)
            self.assertFalse(m2.ran_hand_infer)
            self.assertFalse(m2.ran_eye_infer)
            self.assertEqual(m2.physical_motor_command, WheelchairCommand.STOP)

            # Bounded metric buffer respects max_metric_history=5
            for i in range(8):
                rt.step(frame2, hand_model_available=True, now_s=10.1 + i * 0.05)
            self.assertEqual(len(rt.metric_history), 5)
            self.assertEqual(rt.driver.current_command, WheelchairCommand.STOP)
        finally:
            rt.close()

    def test_calibration_diagnostics_distinguish_deadband_from_raw_separation(self) -> None:
        # Fixed reference profile (independent of operator live recalibrations on disk)
        ref = GazeCalibrationProfile(
            mode="5_point",
            is_calibrated=True,
            center_x=0.483078,
            center_y=0.446353,
            img_left_threshold_x=0.468372,
            img_right_threshold_x=0.495345,
            up_threshold_y=0.326353,
            down_threshold_y=0.448812,
            calibration_schema_version="v2_head_compensated",
        )
        diag = assess_calibration_quality(ref)
        self.assertEqual(diag["quality_grade"], "NARROW")
        self.assertAlmostEqual(diag["horizontal_deadband_span"], 0.027, places=3)
        self.assertAlmostEqual(diag["implied_horizontal_gaze_separation"], 0.0539, places=3)
        self.assertEqual(diag["vertical_status"], "FALLBACK_TRIGGERED")

        calib_path = Path("models/gaze/gaze_calibration.json")
        if calib_path.is_file():
            prof = GazeCalibrationProfile.from_json(calib_path)
            live_diag = assess_calibration_quality(prof)
            expected_h = float(prof.img_right_threshold_x - prof.img_left_threshold_x)
            self.assertAlmostEqual(live_diag["horizontal_deadband_span"], expected_h, places=3)
            self.assertAlmostEqual(live_diag["implied_horizontal_gaze_separation"], 2.0 * expected_h, places=3)

    def test_pi_deployment_runner_headless_dry_run_smoke(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_pi_deployment.py",
                "--no-camera",
                "--headless",
                "--max-frames",
                "4",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_install_script_syntax_and_arch_guard(self) -> None:
        proc = subprocess.run(["bash", "-n", "scripts/install_raspberry_pi.sh"], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        txt = Path("scripts/install_raspberry_pi.sh").read_text(encoding="utf-8")
        self.assertIn('[[ "${ARCH}" != "aarch64" ]]', txt)


if __name__ == "__main__":
    unittest.main()
