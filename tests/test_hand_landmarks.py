"""Automated tests for MediaPipe HandLandmarker extraction, normalization, and STOP safety."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HAND_CONNECTIONS,
    HAND_FEATURE_DIM,
    HandLandmarkerConfig,
    MediaPipeHandLandmarker,
    NUM_HAND_LANDMARKS,
    extract_landmark_array,
    is_valid_normalized_feature,
    normalize_hand_landmarks,
)
from src.hardware import DryRunMotorDriver


class _FakeMediaPipeHandDetector:
    """In-memory mock mimicking MediaPipe Tasks HandLandmarker."""

    def __init__(self, responses=None) -> None:
        self._responses = list(responses) if responses is not None else []
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, mp_image, timestamp_ms: int):
        self.timestamps.append(timestamp_ms)
        if not self._responses:
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        return self._responses.pop(0)

    def close(self) -> None:
        self.closed = True


def _sample_landmarks(offset=(0.0, 0.0, 0.0), scale: float = 1.0):
    ox, oy, oz = offset
    return [
        SimpleNamespace(
            x=ox + scale * (0.02 * i),
            y=oy + scale * (0.015 * i),
            z=oz - scale * (0.005 * i),
        )
        for i in range(NUM_HAND_LANDMARKS)
    ]


class TestHandFeaturesAndNormalization(unittest.TestCase):
    """Tests for 21-landmark extraction, feature shapes, normalization, and zero-scale guard."""

    def test_topology_and_feature_shape(self) -> None:
        self.assertEqual(NUM_HAND_LANDMARKS, 21)
        self.assertEqual(HAND_FEATURE_DIM, 63)
        self.assertEqual(len(HAND_CONNECTIONS), 21)

        lms = _sample_landmarks()
        arr = extract_landmark_array(lms)
        self.assertEqual(arr.shape, (21, 3))
        self.assertEqual(arr.dtype, np.float32)

        feat = normalize_hand_landmarks(lms)
        self.assertEqual(feat.shape, (63,))
        self.assertEqual(feat.dtype, np.float32)
        np.testing.assert_allclose(feat[:3], np.array([0.0, 0.0, 0.0], dtype=np.float32), atol=1e-6)

        reshaped = feat.reshape(21, 3)
        max_norm = float(np.max(np.linalg.norm(reshaped, axis=1)))
        self.assertAlmostEqual(max_norm, 1.0, places=5)

    def test_translation_and_scale_invariance(self) -> None:
        base = normalize_hand_landmarks(_sample_landmarks(offset=(0.1, 0.2, 0.0), scale=1.0))
        shifted_scaled = normalize_hand_landmarks(
            _sample_landmarks(offset=(0.5, 0.6, -0.3), scale=2.75)
        )
        np.testing.assert_allclose(base, shifted_scaled, atol=1e-5)

    def test_zero_scale_and_invalid_landmark_rejection(self) -> None:
        stacked = [SimpleNamespace(x=0.4, y=0.5, z=-0.1) for _ in range(21)]
        with self.assertRaises(ValueError):
            normalize_hand_landmarks(stacked)

        # Zero vectors and non-wrist-centered vectors must never pass classifier input validation.
        self.assertFalse(is_valid_normalized_feature(np.zeros(63, dtype=np.float32)))
        non_wrist_zero = np.ones(63, dtype=np.float32) * 0.2
        self.assertFalse(is_valid_normalized_feature(non_wrist_zero))

        with self.assertRaises(ValueError):
            extract_landmark_array(stacked[:10])

        bad_nan = [SimpleNamespace(x=float("nan"), y=0.1, z=0.0)] + stacked[1:]
        with self.assertRaises(ValueError):
            extract_landmark_array(bad_nan)

    def test_degenerate_landmarks_rejected_by_landmarker_and_no_stale_features(self) -> None:
        valid_det = SimpleNamespace(
            hand_landmarks=[_sample_landmarks()],
            handedness=[[SimpleNamespace(category_name="Left", score=0.92)]],
        )
        stacked_det = SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]],
            handedness=[[SimpleNamespace(category_name="Left", score=0.80)]],
        )
        missing_det = SimpleNamespace(hand_landmarks=[], handedness=[])
        fake_detector = _FakeMediaPipeHandDetector(
            responses=[valid_det, stacked_det, missing_det]
        )

        with MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH),
            landmarker_factory=lambda cfg: fake_detector,
        ) as lm:
            frame = CameraFrame(
                data=np.zeros((480, 640, 3), dtype=np.uint8),
                width=640,
                height=480,
                timestamp_s=2.0,
                frame_id=1,
                status=CameraStatus.OK,
            )
            r_valid = lm.process_frame(frame)
            self.assertTrue(r_valid.valid)
            self.assertTrue(r_valid.hand_detected)
            self.assertTrue(is_valid_normalized_feature(r_valid.normalized_features))

            # Degenerate zero-scale sample must be marked invalid with no features
            r_degen = lm.process_frame(frame)
            self.assertFalse(r_degen.valid)
            self.assertFalse(r_degen.hand_detected)
            self.assertIsNone(r_degen.landmarks)
            self.assertIsNone(r_degen.normalized_features)
            self.assertIn("invalid_landmarks", r_degen.error or "")

            # Subsequent missing-hand frame must not retain prior valid features
            r_miss = lm.process_frame(frame)
            self.assertTrue(r_miss.valid)
            self.assertFalse(r_miss.hand_detected)
            self.assertIsNone(r_miss.landmarks)
            self.assertIsNone(r_miss.normalized_features)


class TestMediaPipeHandLandmarker(unittest.TestCase):
    """Tests covering real model initialization plus mocked inference/safety cases."""

    def test_real_official_model_initialization_and_blank_frame(self) -> None:
        """Uses the actual downloaded hand_landmarker.task on a blank frame (no webcam)."""
        self.assertTrue(DEFAULT_HAND_MODEL_PATH.is_file())
        landmarker = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH, num_hands=1)
        )
        self.assertTrue(landmarker.initialize(), msg=landmarker.last_error)
        self.assertTrue(landmarker.is_initialized)

        blank_frame = CameraFrame(
            data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480,
            timestamp_s=1.0,
            frame_id=1,
            status=CameraStatus.OK,
        )
        res = landmarker.process_frame(blank_frame)
        self.assertTrue(res.valid)
        self.assertFalse(res.hand_detected)
        self.assertIsNone(res.landmarks)
        self.assertIsNone(res.normalized_features)
        landmarker.close()
        self.assertFalse(landmarker.is_initialized)

    def test_missing_model_handling(self) -> None:
        missing = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=Path("models/hand/missing_model.task"))
        )
        self.assertFalse(missing.initialize())
        self.assertFalse(missing.is_initialized)
        self.assertIn("missing", (missing.last_error or "").lower())

    def test_invalid_inputs_and_uninitialized_handling(self) -> None:
        fake_detector = _FakeMediaPipeHandDetector()
        lm = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH),
            landmarker_factory=lambda cfg: fake_detector,
        )

        # Uninitialized call
        valid_frame = CameraFrame(
            data=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480,
            timestamp_s=1.0,
            frame_id=1,
            status=CameraStatus.OK,
        )
        uninit_res = lm.process_frame(valid_frame)
        self.assertFalse(uninit_res.valid)

        self.assertTrue(lm.initialize())
        self.assertFalse(lm.process_frame(None).valid)

        failed_frame = CameraFrame(
            data=None,
            width=0,
            height=0,
            timestamp_s=1.1,
            frame_id=2,
            status=CameraStatus.READ_FAILED,
        )
        self.assertFalse(lm.process_frame(failed_frame).valid)

        gray_frame = CameraFrame(
            data=np.zeros((480, 640), dtype=np.uint8),
            width=640,
            height=480,
            timestamp_s=1.2,
            frame_id=3,
            status=CameraStatus.OK,
        )
        self.assertFalse(lm.process_frame(gray_frame).valid)
        lm.close()

    def test_valid_extraction_handedness_monotonic_timestamps_cleanup_and_stop(self) -> None:
        detection = SimpleNamespace(
            hand_landmarks=[_sample_landmarks()],
            handedness=[[SimpleNamespace(category_name="Right", score=0.97)]],
        )
        empty = SimpleNamespace(hand_landmarks=[], handedness=[])
        fake_detector = _FakeMediaPipeHandDetector(responses=[detection, empty])

        fusion = SafetyFusionEngine(FusionConfig())
        controller = SafetyController(SafetyConfig())
        driver = DryRunMotorDriver()

        with MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH),
            landmarker_factory=lambda cfg: fake_detector,
        ) as lm:
            # Two frames with identical timestamp_s -> must emit strictly monotonic ms
            f1 = CameraFrame(
                data=np.zeros((480, 640, 3), dtype=np.uint8),
                width=640,
                height=480,
                timestamp_s=5.0,
                frame_id=1,
                status=CameraStatus.OK,
            )
            f2 = CameraFrame(
                data=np.zeros((480, 640, 3), dtype=np.uint8),
                width=640,
                height=480,
                timestamp_s=5.0,
                frame_id=2,
                status=CameraStatus.OK,
            )

            r1 = lm.process_frame(f1)
            self.assertTrue(r1.valid)
            self.assertTrue(r1.hand_detected)
            self.assertEqual(r1.landmarks.shape, (21, 3))
            self.assertEqual(r1.normalized_features.shape, (63,))
            self.assertEqual(r1.handedness, "Right")
            self.assertAlmostEqual(r1.handedness_score, 0.97, places=4)

            r2 = lm.process_frame(f2)
            self.assertTrue(r2.valid)
            self.assertFalse(r2.hand_detected)
            self.assertGreater(r2.timestamp_ms, r1.timestamp_ms)

            # Enforce STOP-only behavior even when hand is detected in P2.1
            fused = fusion.fuse(MultimodalInput(frame=f1, hand=None, timestamp_s=5.0), now_s=5.0)
            vetted = controller.evaluate(fused, camera_ok=f1.is_valid, now_s=5.0)
            driver.send_command(vetted)
            self.assertEqual(vetted.command, WheelchairCommand.STOP)
            self.assertEqual(driver.current_command, WheelchairCommand.STOP)

        self.assertTrue(fake_detector.closed)
        self.assertFalse(lm.is_initialized)
        driver.close()


if __name__ == "__main__":
    unittest.main()
