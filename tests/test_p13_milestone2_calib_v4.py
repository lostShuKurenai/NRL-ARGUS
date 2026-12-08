"""Unit tests for P13 Milestone 2: Calibration V4, IndependentXYRidge, Checkpoint SHA-256 Registry & Quality Checks."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.base import GazeDirection
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.inference import GazeInferenceResult, extract_screen_feature_vector
from src.gaze.personalized_dataset import check_sample_quality
from src.gaze.screen_calibration import (
    IndependentXYRidgeCalibrator,
    compare_screen_calibrators,
    load_screen_calibration,
    validate_calibration_diversity,
)


def _synthetic_9_target_data(seed: int = 13) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = [0.15, 0.50, 0.85]
    ys = [0.15, 0.50, 0.85]
    fit_f, fit_xy, val_f, val_xy = [], [], [], []
    for ty in ys:
        for tx in xs:
            for split_f, split_xy, n in ((fit_f, fit_xy, 6), (val_f, val_xy, 3)):
                for _ in range(n):
                    # Anisotropic mapping: horizontal strongly linear in feat0, vertical warped in feat1 + head pitch feat3
                    fx = (tx - 0.50) * 0.70 + rng.normal(0.0, 0.008)
                    fy = np.sign(ty - 0.50) * (abs(ty - 0.50) ** 0.8) * 0.45 + rng.normal(0.0, 0.006)
                    hy = rng.normal(0.0, 0.04)
                    hp = (ty - 0.50) * 0.12 + rng.normal(0.0, 0.01)
                    split_f.append([fx, fy, hy, hp, fx * 0.9, fy * 0.9, 0.28, 0.0])
                    split_xy.append([tx, ty])
    return (
        np.asarray(fit_f, dtype=np.float32),
        np.asarray(fit_xy, dtype=np.float32),
        np.asarray(val_f, dtype=np.float32),
        np.asarray(val_xy, dtype=np.float32),
    )


class TestP13Milestone2CalibV4(unittest.TestCase):
    def test_independent_xy_ridge_and_compare_v4_metrics(self) -> None:
        fit_f, fit_xy, val_f, val_xy = _synthetic_9_target_data()
        cal = IndependentXYRidgeCalibrator().fit(fit_f, fit_xy)
        self.assertTrue(cal.is_fitted)
        preds = cal.predict(val_f)
        self.assertEqual(preds.shape, val_xy.shape)
        self.assertLess(float(np.sqrt(np.mean((preds - val_xy) ** 2))), 0.06)

        reloaded = IndependentXYRidgeCalibrator.from_dict(cal.to_dict())
        np.testing.assert_allclose(reloaded.predict(val_f), preds, atol=1e-5)

        cmp_res = compare_screen_calibrators(
            fit_f,
            fit_xy,
            val_f,
            val_xy,
            gaze_backend="gazenet_ds_cnn_onnx",
            filter_outliers=False,
            min_mlp_samples=9999,
        )
        self.assertIn("independent_xy_metrics", cmp_res)
        self.assertIn("calibration_v4_summary", cmp_res)
        best = cmp_res["best_metrics"]
        self.assertGreaterEqual(best.valid_sample_ratio, 0.99)
        self.assertAlmostEqual(best.calibration_coverage, 1.0, places=3)
        self.assertIsInstance(best.per_region_error, dict)
        self.assertGreater(best.axis_dynamic_range[0], 0.01)
        self.assertGreater(best.axis_dynamic_range[1], 0.01)
        self.assertLess(best.horizontal_rmse_norm, 0.06)
        self.assertLess(best.vertical_rmse_norm, 0.06)

    def test_diversity_validation_catches_narrow_vertical_range(self) -> None:
        rng = np.random.default_rng(7)
        feats = np.column_stack(
            [
                rng.uniform(-0.2, 0.2, size=27),
                rng.normal(0.0, 0.0005, size=27),
            ]
        )
        targets = np.tile([[0.2, 0.5], [0.5, 0.5], [0.8, 0.5]], (9, 1))
        ok, rx, ry, cov, reasons = validate_calibration_diversity(feats, targets, expected_targets_count=9)
        self.assertFalse(ok)
        self.assertLess(ry, 0.004)
        self.assertLess(cov, 0.75)
        self.assertTrue(any("low_vertical_range" in r for r in reasons))
        self.assertTrue(any("incomplete_target_coverage" in r for r in reasons))

    def test_calibration_registry_isolates_by_checkpoint_sha_and_preproc(self) -> None:
        fit_f, fit_xy, _, _ = _synthetic_9_target_data(seed=21)
        cal = IndependentXYRidgeCalibrator().fit(fit_f, fit_xy)
        sha_a = "aaaa1111222233334444555566667777"
        sha_b = "bbbb9999888877776666555544443333"
        with tempfile.TemporaryDirectory() as td:
            reg = CalibrationRegistry(Path(td))
            saved = reg.save_profile(
                cal,
                user_id="p001",
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                recommended_mode="LARGE_TARGET_FALLBACK",
                validation_rmse_norm=0.052,
                validation_ang_deg=2.4,
                checkpoint_sha256=sha_a,
                screen_geometry="1280x720",
                preprocessing_version="argus_eye_64x96_canthal_v3",
                calibration_v4_metrics={"vertical_rmse_norm": 0.055},
            )
            self.assertTrue(saved.is_file())
            hit = reg.load_profile(
                user_id="p001",
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                checkpoint_sha256=sha_a,
                screen_geometry="1280x720",
                preprocessing_version="argus_eye_64x96_canthal_v3",
            )
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["checkpoint_sha256"], sha_a)

            # Different checkpoint SHA-256 -> isolated / None
            self.assertIsNone(
                reg.load_profile(
                    user_id="p001",
                    gaze_backend="gazenet_ds_cnn_onnx",
                    camera_signature="640x480_MJPG",
                    checkpoint_sha256=sha_b,
                    screen_geometry="1280x720",
                )
            )
            # Direct load_screen_calibration check against tampered expected hash
            self.assertIsNone(
                load_screen_calibration(
                    saved,
                    expected_backend="gazenet_ds_cnn_onnx",
                    expected_checkpoint_sha256=sha_b,
                )
            )
            # Different screen geometry or preprocessing version -> rejected
            self.assertIsNone(
                reg.load_profile(
                    user_id="p001",
                    gaze_backend="gazenet_ds_cnn_onnx",
                    camera_signature="640x480_MJPG",
                    checkpoint_sha256=sha_a,
                    screen_geometry="1920x1080",
                )
            )
            self.assertIsNone(
                reg.load_profile(
                    user_id="p001",
                    gaze_backend="gazenet_ds_cnn_onnx",
                    camera_signature="640x480_MJPG",
                    checkpoint_sha256=sha_a,
                    screen_geometry="1280x720",
                    preprocessing_version="legacy_v1",
                )
            )

    def test_sample_quality_and_feature_vector_dimensions(self) -> None:
        geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.29,
            right_ear=0.29,
            mean_ear=0.29,
            iris_rel_x=0.12,
            iris_rel_y=-0.08,
            head_yaw_rad=0.05,
            head_pitch_rad=-0.04,
            partial_occlusion=False,
            confidence=0.95,
            head_roll_rad=0.01,
        )
        ok, msg, prev = check_sample_quality(geom, eye_state=EyeState.OPEN, prev_vec=None)
        self.assertTrue(ok, msg)
        # Immediate duplicate frame rejected
        ok_dup, msg_dup, _ = check_sample_quality(geom, eye_state=EyeState.OPEN, prev_vec=prev)
        self.assertFalse(ok_dup)
        self.assertEqual(msg_dup, "near_duplicate_frame")
        # Blink rejected
        ok_blink, _, _ = check_sample_quality(geom, eye_state=EyeState.CLOSED, prev_vec=None)
        self.assertFalse(ok_blink)

        face_res = FaceLandmarkResult(
            face_detected=True,
            valid=True,
            eye_geometry=geom,
            timestamp_ms=100,
            inference_latency_ms=4.0,
        )
        gaze_geom = GazeInferenceResult(
            valid=True,
            yaw_rad=-0.1,
            pitch_rad=0.05,
            discrete_direction=GazeDirection.CENTER,
            confidence=0.95,
            backend_used="geometric",
        )
        gaze_neural = GazeInferenceResult(
            valid=True,
            yaw_rad=-0.1,
            pitch_rad=0.05,
            discrete_direction=GazeDirection.CENTER,
            confidence=0.95,
            backend_used="gazenet_ds_cnn_onnx",
        )
        f_geom = extract_screen_feature_vector(face_res, gaze_geom)
        self.assertIsNotNone(f_geom)
        self.assertEqual(len(f_geom), 7)
        f_neural_only = extract_screen_feature_vector(
            face_res, gaze_neural, include_geom_with_neural=False
        )
        self.assertIsNotNone(f_neural_only)
        self.assertEqual(len(f_neural_only), 2)
        f_neural_plus_geom = extract_screen_feature_vector(
            face_res, gaze_neural, include_geom_with_neural=True
        )
        self.assertIsNotNone(f_neural_plus_geom)
        self.assertEqual(len(f_neural_plus_geom), 7)


if __name__ == "__main__":
    unittest.main()
