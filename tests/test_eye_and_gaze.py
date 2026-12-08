"""Unit tests for P3 eye tracking, blink timing, gaze calibration, and estimator."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus
from src.eye import (
    BlinkDetectorConfig,
    BlinkEvent,
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    LEFT_EYE_EAR_INDICES,
    LEFT_IRIS_INDICES,
    MediaPipeFaceLandmarker,
    RIGHT_EYE_EAR_INDICES,
    RIGHT_IRIS_INDICES,
    TimestampBlinkDetector,
    calculate_ear,
    extract_eye_geometry,
)
from src.gaze import (
    FIVE_POINT_TARGETS,
    GazeCalibrator,
    GazeDirection,
    GeometricGazeEstimator,
    build_optional_pytorch_gaze_regressor,
)


def _mock_face_landmarks(
    *,
    ear_height: float = 0.020,
    iris_x_offset: float = 0.0,
    iris_y_offset: float = 0.0,
    occlude_right: bool = False,
):
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def set_eye(indices, cx, cy, half_w=0.04):
        # [left_corner, upper1, upper2, right_corner, lower2, lower1]
        coords = [
            (cx - half_w, cy),
            (cx - half_w * 0.4, cy - ear_height),
            (cx + half_w * 0.4, cy - ear_height),
            (cx + half_w, cy),
            (cx + half_w * 0.4, cy + ear_height),
            (cx - half_w * 0.4, cy + ear_height),
        ]
        for idx, (x, y) in zip(indices, coords):
            lms[idx] = SimpleNamespace(x=x, y=y, z=0.0)

    def set_iris(indices, cx, cy):
        for dx, dy, idx in zip((-0.004, 0.0, 0.004, 0.0), (0.0, -0.004, 0.0, 0.004), indices):
            lms[idx] = SimpleNamespace(x=cx + dx, y=cy + dy, z=0.0)

    set_eye(LEFT_EYE_EAR_INDICES, 0.65, 0.40)
    set_iris(LEFT_IRIS_INDICES, 0.65 + iris_x_offset, 0.40 + iris_y_offset)

    if occlude_right:
        for idx in RIGHT_EYE_EAR_INDICES:
            lms[idx] = SimpleNamespace(x=0.35, y=0.40, z=0.0)
    else:
        set_eye(RIGHT_EYE_EAR_INDICES, 0.35, 0.40)
        set_iris(RIGHT_IRIS_INDICES, 0.35 + iris_x_offset, 0.40 + iris_y_offset)
    return lms


class TestEyeTrackingAndFaceLandmarker(unittest.TestCase):
    """Tests for real FaceLandmarker init, EAR, partial occlusion, and blink timing."""

    def test_real_official_face_model_initialization_and_blank_frame(self) -> None:
        self.assertTrue(DEFAULT_FACE_MODEL_PATH.is_file())
        fl = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH))
        self.assertTrue(fl.initialize(), msg=fl.last_error)

        blank = CameraFrame(
            data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480,
            timestamp_s=1.0,
            frame_id=1,
            status=CameraStatus.OK,
        )
        res = fl.process_frame(blank)
        self.assertTrue(res.valid)
        self.assertFalse(res.face_detected)
        fl.close()
        self.assertFalse(fl.is_initialized)

    def test_missing_face_model_fails_safely(self) -> None:
        fl = MediaPipeFaceLandmarker(
            FaceLandmarkerConfig(model_path=Path("models/eye/missing.task"))
        )
        self.assertFalse(fl.initialize())

    def test_ear_and_partial_occlusion_handling(self) -> None:
        open_lms = _mock_face_landmarks(ear_height=0.020)
        geom = extract_eye_geometry(open_lms, image_width=640, image_height=480)
        self.assertTrue(geom.valid)
        self.assertFalse(geom.partial_occlusion)
        self.assertGreater(geom.mean_ear, 0.25)

        occl_lms = _mock_face_landmarks(ear_height=0.020, occlude_right=True)
        geom_occl = extract_eye_geometry(occl_lms, image_width=640, image_height=480)
        self.assertTrue(geom_occl.valid)
        self.assertTrue(geom_occl.partial_occlusion)
        self.assertIsNotNone(geom_occl.left_ear)
        self.assertIsNone(geom_occl.right_ear)

        # Invalid eye polygon returns None
        self.assertIsNone(calculate_ear(np.zeros((6, 2), dtype=np.float32)))

    def test_timestamp_blink_detector_timing_and_missing_face(self) -> None:
        det = TimestampBlinkDetector(
            BlinkDetectorConfig(
                close_ear_threshold=0.21,
                hysteresis_margin=0.03,
                min_blink_duration_s=0.05,
                long_blink_duration_s=0.70,
                double_blink_window_s=0.55,
            )
        )
        # First blink immediately after startup must be SINGLE_BLINK (not false DOUBLE_BLINK!)
        m0 = det.update_from_ear(0.30, 0.05)
        self.assertEqual(m0.state, EyeState.OPEN)
        det.update_from_ear(0.14, 0.10)
        m1 = det.update_from_ear(0.30, 0.22)
        self.assertEqual(m1.blink_event, BlinkEvent.SINGLE_BLINK)
        self.assertEqual(det.single_blink_count, 1)
        self.assertEqual(det.double_blink_count, 0)

        # Second normal blink within window -> DOUBLE_BLINK
        det.update_from_ear(0.14, 0.40)
        m2 = det.update_from_ear(0.30, 0.52)
        self.assertEqual(m2.blink_event, BlinkEvent.DOUBLE_BLINK)
        self.assertEqual(det.double_blink_count, 1)

        # Long blink fires immediately once duration >= 0.70s even before opening
        det.update_from_ear(0.14, 1.00)
        m_mid = det.update_from_ear(0.14, 1.75)
        self.assertEqual(m_mid.blink_event, BlinkEvent.LONG_BLINK)
        self.assertEqual(det.long_blink_count, 1)

        # Missing face resets ongoing closure safely
        det.update_from_ear(0.14, 2.50)
        m_miss = det.update_from_ear(None, 3.50, face_detected=False)
        self.assertEqual(m_miss.state, EyeState.UNKNOWN)
        self.assertEqual(m_miss.blink_event, BlinkEvent.NONE)


class TestGazeCalibrationAndEstimator(unittest.TestCase):
    """Verify 5-point calibration, user-relative gaze directions, and optional PyTorch regressor."""

    def test_five_point_calibration_and_estimation(self) -> None:
        cal = GazeCalibrator(mode="5_point")
        for _ in range(6):
            cal.add_sample("CENTER", iris_rel_x=0.50, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("USER_LEFT", iris_rel_x=0.72, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("USER_RIGHT", iris_rel_x=0.28, iris_rel_y=0.50, ear=0.31)
            cal.add_sample("UP", iris_rel_x=0.50, iris_rel_y=0.25, ear=0.31)
            cal.add_sample("DOWN", iris_rel_x=0.50, iris_rel_y=0.75, ear=0.31)
        for _ in FIVE_POINT_TARGETS:
            cal.advance_target()

        profile = cal.finalize()
        self.assertTrue(profile.is_calibrated)
        est = GeometricGazeEstimator(profile)

        # User looks physical LEFT -> iris shifts to +x in unmirrored raw image
        g_left = extract_eye_geometry(_mock_face_landmarks(iris_x_offset=0.025))
        out_left = est.estimate_from_geometry(g_left, eye_state=EyeState.OPEN, timestamp_s=1.0)
        self.assertEqual(out_left.direction, GazeDirection.LEFT)

        # User looks physical RIGHT -> iris shifts to -x in unmirrored raw image
        g_right = extract_eye_geometry(_mock_face_landmarks(iris_x_offset=-0.025))
        out_right = est.estimate_from_geometry(g_right, eye_state=EyeState.OPEN, timestamp_s=1.1)
        self.assertEqual(out_right.direction, GazeDirection.RIGHT)

        # Closed eyes must yield UNKNOWN
        out_closed = est.estimate_from_geometry(g_left, eye_state=EyeState.CLOSED, timestamp_s=1.2)
        self.assertEqual(out_closed.direction, GazeDirection.UNKNOWN)

        # Optional PyTorch gaze regressor forward pass check
        reg = build_optional_pytorch_gaze_regressor(input_dim=8)
        import torch

        self.assertEqual(reg(torch.zeros((2, 8))).shape, (2, 2))

    def test_calibration_and_estimator_apply_consistent_head_pose_compensation(self) -> None:
        cal = GazeCalibrator(mode="5_point")
        # User holds steady head yaw (+0.2 rad = turned user-left); eyes counter-rotate right (-x),
        # so raw iris_rel_x shifts by -0.15*sin(yaw) while compensated iris_rel_x stays at 0.50.
        yaw = 0.20
        import math
        yaw_offset = 0.15 * math.sin(yaw)
        for _ in range(5):
            cal.add_sample("CENTER", iris_rel_x=0.50 - yaw_offset, iris_rel_y=0.50, head_yaw_rad=yaw, ear=0.31)
            cal.add_sample("USER_LEFT", iris_rel_x=0.70 - yaw_offset, iris_rel_y=0.50, head_yaw_rad=yaw, ear=0.31)
            cal.add_sample("USER_RIGHT", iris_rel_x=0.30 - yaw_offset, iris_rel_y=0.50, head_yaw_rad=yaw, ear=0.31)
            cal.add_sample("UP", iris_rel_x=0.50 - yaw_offset, iris_rel_y=0.25, head_yaw_rad=yaw, ear=0.31)
            cal.add_sample("DOWN", iris_rel_x=0.50 - yaw_offset, iris_rel_y=0.75, head_yaw_rad=yaw, ear=0.31)
        for _ in FIVE_POINT_TARGETS:
            cal.advance_target()

        profile = cal.finalize()
        self.assertAlmostEqual(profile.center_x, 0.50, places=4)
        self.assertAlmostEqual(profile.img_left_threshold_x, 0.40, places=4)
        self.assertAlmostEqual(profile.img_right_threshold_x, 0.60, places=4)


if __name__ == "__main__":
    unittest.main()
