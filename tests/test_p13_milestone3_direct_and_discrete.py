"""Unit tests for P13-E Direct 2D Screen Gaze Estimation and P13-F Discrete Target Classifier."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze import (
    Direct2DScreenEstimator,
    DiscreteTargetClassifier,
    GazeInferenceConfig,
    GazeInferenceEngine,
    ScreenPlaneGeometry,
    apply_experimental_target_assist,
    compare_direct_screen_estimators,
    evaluate_discrete_target_classifiers,
    gaze_ray_screen_intersection_baseline,
    target_xy_to_discrete_label,
)
from src.gaze.gaze_net import ARGUSGazeNet, ARGUSGazeNetConfig
from src.gaze.screen_calibration import NINE_POINT_SCREEN_TARGETS
from tests.test_eye_and_gaze import _mock_face_landmarks


class TestP13Milestone3DirectAndDiscrete(unittest.TestCase):
    def test_encode_features_matches_forward_and_engine_embedding(self) -> None:
        model = ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")).eval()
        le = torch.randn(2, 3, 64, 96)
        re = torch.randn(2, 3, 64, 96)
        fg = torch.randn(2, 8)
        with torch.no_grad():
            emb = model.encode_features(le, re, fg)
            out1 = model.head(emb)
            out2 = model(le, re, fg)
        self.assertEqual(tuple(emb.shape), (2, 288))
        torch.testing.assert_close(out1, out2)

        eng = GazeInferenceEngine(
            GazeInferenceConfig(backend="gazenet_ds_cnn_full", allow_geometric_fallback=False, cpu_threads=2)
        )
        self.assertTrue(eng.initialize())
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        lms = _mock_face_landmarks(iris_x_offset=0.01, iris_y_offset=-0.01, ear_height=0.024)
        geom = extract_eye_geometry(lms, image_width=640, image_height=480)
        f_res = FaceLandmarkResult(
            face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=10, inference_latency_ms=1.0
        )
        emb_np = eng.extract_encoder_embedding(img, f_res, lms)
        self.assertIsNotNone(emb_np)
        assert emb_np is not None
        self.assertEqual(emb_np.shape, (288,))
        self.assertTrue(np.all(np.isfinite(emb_np)))

    def test_ray_intersection_sign_conventions_and_direct_2d_comparison(self) -> None:
        geom_spec = ScreenPlaneGeometry(
            screen_width_cm=34.0,
            screen_height_cm=19.0,
            viewing_distance_cm=55.0,
            camera_offset_y_cm=-10.0,
        )
        # [left, right, up(+pitch), down(-pitch)] around slight downward center pitch (~ -0.18 rad)
        yp = np.array(
            [
                [-0.20, -0.18],
                [+0.20, -0.18],
                [0.0, +0.02],
                [0.0, -0.35],
            ],
            dtype=np.float32,
        )
        hits = gaze_ray_screen_intersection_baseline(yp, geometry=geom_spec)
        self.assertLess(hits[0, 0], hits[1, 0])  # left < right
        self.assertLess(hits[2, 1], hits[3, 1])  # looking up -> smaller screen y

        rng = np.random.default_rng(17)
        geom_rows, ang_rows, emb_rows, xy_rows = [], [], [], []
        for _, tx, ty in NINE_POINT_SCREEN_TARGETS:
            for _ in range(4):
                nx = (tx - 0.5) * 0.40 + rng.normal(0.0, 0.012)
                ny = (ty - 0.5) * -0.30 + rng.normal(0.0, 0.010)
                gx = (tx - 0.5) * 0.25 + rng.normal(0.0, 0.01)
                gy = (ty - 0.5) * 0.20 + rng.normal(0.0, 0.01)
                geom_rows.append([gx, gy, rng.normal(0.0, 0.02), (ty - 0.5) * 0.05, 0.0])
                ang_rows.append([nx, ny])
                # Correlated residual signal inside a 32D embedding
                emb = np.concatenate([[nx, ny, gx, gy], rng.normal(0.0, 0.2, size=28)])
                emb_rows.append(emb)
                xy_rows.append([tx, ty])

        res = compare_direct_screen_estimators(
            geom_features=np.asarray(geom_rows, dtype=np.float32),
            neural_angles=np.asarray(ang_rows, dtype=np.float32),
            screen_xy=np.asarray(xy_rows, dtype=np.float32),
            encoder_embeddings=np.asarray(emb_rows, dtype=np.float32),
            screen_geometry=geom_spec,
        )
        self.assertEqual(res["experimental_tag"], Direct2DScreenEstimator.EXPERIMENTAL_TAG)
        for key in ("geometric_only", "neural_angle", "combined_neural_geom", "frozen_encoder_residual"):
            self.assertIn(key, res["methods"])
            self.assertEqual(res["methods"][key]["grouped_cv_folds"], 9)
            self.assertTrue(res["methods"][key]["non_degenerate"])
            self.assertLess(res["methods"][key]["vertical_rmse_norm"], 0.12)

    def test_discrete_target_classifiers_neutral_unknown_and_guarded_mlp(self) -> None:
        self.assertEqual(target_xy_to_discrete_label(0.50, 0.50, mode="quadrant4"), "NEUTRAL")
        self.assertEqual(target_xy_to_discrete_label(0.15, 0.15, mode="quadrant4"), "TOP_LEFT")
        self.assertEqual(target_xy_to_discrete_label(0.85, 0.50, mode="horizontal2"), "RIGHT")

        rng = np.random.default_rng(99)
        centers = {
            "TOP_LEFT": np.array([-1.0, 1.0, -0.5]),
            "TOP_RIGHT": np.array([1.0, 1.0, 0.5]),
            "BOTTOM_LEFT": np.array([-1.0, -1.0, -0.5]),
            "BOTTOM_RIGHT": np.array([1.0, -1.0, 0.5]),
            "NEUTRAL": np.array([0.0, 0.0, 0.0]),
        }
        fit_f, fit_xy, val_f, val_xy = [], [], [], []
        xy_map = {
            "TOP_LEFT": (0.20, 0.20),
            "TOP_RIGHT": (0.80, 0.20),
            "BOTTOM_LEFT": (0.20, 0.80),
            "BOTTOM_RIGHT": (0.80, 0.80),
            "NEUTRAL": (0.50, 0.50),
        }
        for lbl, vec in centers.items():
            for _ in range(10):
                fit_f.append(vec + rng.normal(0.0, 0.15, size=3))
                fit_xy.append(xy_map[lbl])
            for _ in range(4):
                val_f.append(vec + rng.normal(0.0, 0.15, size=3))
                val_xy.append(xy_map[lbl])

        fit_arr = np.asarray(fit_f, dtype=np.float32)
        val_arr = np.asarray(val_f, dtype=np.float32)
        fit_xy_arr = np.asarray(fit_xy, dtype=np.float32)
        val_xy_arr = np.asarray(val_xy, dtype=np.float32)

        eval_q4 = evaluate_discrete_target_classifiers(
            fit_arr, fit_xy_arr, val_arr, val_xy_arr, target_mode="quadrant4", min_mlp_samples=36
        )
        for meth in ("ridge_softmax", "mahalanobis_gaussian", "guarded_mlp"):
            self.assertGreater(eval_q4["methods"][meth]["accuracy_all"], 0.80)

        # Verify MLP refuses tiny datasets
        eval_small = evaluate_discrete_target_classifiers(
            fit_arr[:15], fit_xy_arr[:15], val_arr, val_xy_arr, target_mode="quadrant4", min_mlp_samples=36
        )
        self.assertTrue(str(eval_small["methods"]["guarded_mlp"]["status"]).startswith("SKIPPED_INSUFFICIENT_DATA"))

        # Verify OOD / center neutral / low-confidence UNKNOWN gating
        maha = DiscreteTargetClassifier(target_mode="quadrant4", method="mahalanobis_gaussian").fit(
            fit_arr, [target_xy_to_discrete_label(x, y) for x, y in fit_xy_arr]
        )
        ood_pred = maha.predict(np.array([[25.0, -25.0, 12.0]], dtype=np.float32))
        self.assertEqual(ood_pred[0][0], "UNKNOWN")

        assist = apply_experimental_target_assist(
            (0.22, 0.24), "TOP_LEFT", 0.91, layout_mode="focus4", min_assist_confidence=0.65
        )
        self.assertEqual(assist["raw_cursor_xy"], (0.22, 0.24))
        self.assertEqual(assist["suggested_target_slot"], "TOP_LEFT")
        self.assertTrue(assist["experimental_assist_active"])

        assist_uncertain = apply_experimental_target_assist(
            (0.22, 0.24), "UNKNOWN", 0.40, layout_mode="focus4", min_assist_confidence=0.65
        )
        self.assertIsNone(assist_uncertain["suggested_target_slot"])
        self.assertFalse(assist_uncertain["experimental_assist_active"])


if __name__ == "__main__":
    unittest.main()
