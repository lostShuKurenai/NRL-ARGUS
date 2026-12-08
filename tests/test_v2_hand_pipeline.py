"""Unit tests for V2 hand features (104D), standardization, false-move metrics, and top-3 output."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.hand import (
    DEFAULT_SELECTED_CHECKPOINT_PATH,
    DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    HandGestureLabel,
    HandLandmarkerConfig,
)
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.dataset import (
    TRAINABLE_GESTURE_CLASSES,
    assign_explicit_session_splits,
    HandSampleRecord,
    compute_landmark_hash,
)
from src.hand.geometry_features import (
    SCHEMA_V3_FLEX_GEOM_104D,
    extract_feature_vector,
)
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import load_hand_checkpoint
from src.hand.training import (
    TrainingConfig,
    compute_false_movement_intent_metrics,
    fit_feature_standardizer,
    train_hand_classifier,
)
from tests.test_dataset_and_training import _pointing_hand


class TestV2HandPipeline(unittest.TestCase):
    """Verify 104D flexion features, train-only standardization, and safety metrics."""

    def test_104d_feature_shape_and_direction_preservation(self) -> None:
        left_pts = _pointing_hand(1.0, 0.0)
        right_pts = _pointing_hand(-1.0, 0.0)
        f_left = extract_feature_vector(left_pts, SCHEMA_V3_FLEX_GEOM_104D)
        f_right = extract_feature_vector(right_pts, SCHEMA_V3_FLEX_GEOM_104D)
        self.assertEqual(f_left.shape, (104,))
        self.assertTrue(np.all(np.isfinite(f_left)))
        self.assertGreater(float(np.linalg.norm(f_left - f_right)), 0.5)

    def test_training_only_standardizer_saved_and_used_by_classifier_with_top3(self) -> None:
        rng = np.random.default_rng(7)
        X_tr, y_tr, X_val, y_val = [], [], [], []
        for cls_idx in range(len(TRAINABLE_GESTURE_CLASSES)):
            ang = cls_idx * 0.85
            base = extract_feature_vector(_pointing_hand(np.cos(ang), np.sin(ang)), SCHEMA_V3_FLEX_GEOM_104D)
            for _ in range(8):
                X_tr.append(base + rng.normal(0.0, 0.015, size=104).astype(np.float32))
                y_tr.append(cls_idx)
            for _ in range(3):
                X_val.append(base + rng.normal(0.0, 0.015, size=104).astype(np.float32))
                y_val.append(cls_idx)
        X_tr_arr = np.stack(X_tr)
        y_tr_arr = np.array(y_tr, dtype=np.int64)
        X_val_arr = np.stack(X_val)
        y_val_arr = np.array(y_val, dtype=np.int64)

        expected_mean, expected_std = fit_feature_standardizer(X_tr_arr)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "v2_std.pt"
            summary = train_hand_classifier(
                X_tr_arr,
                y_tr_arr,
                X_val_arr,
                y_val_arr,
                schema_version=SCHEMA_V3_FLEX_GEOM_104D,
                checkpoint_path=ckpt,
                config=TrainingConfig(
                    epochs=6,
                    batch_size=16,
                    patience=4,
                    hidden_dims=(64, 32),
                    dropout=0.2,
                    use_layernorm=True,
                    standardize_features=True,
                    label_smoothing=0.05,
                    lr_scheduler="cosine",
                    model_variant="test_v2_std",
                ),
            )
            self.assertIn("false_movement_intent", summary["validation_metrics"])
            _, payload = load_hand_checkpoint(ckpt)
            self.assertTrue(payload["feature_standardization"]["enabled"])
            np.testing.assert_allclose(payload["feature_standardization"]["mean"], expected_mean, atol=1e-5)
            np.testing.assert_allclose(payload["feature_standardization"]["std"], expected_std, atol=1e-5)

            clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=ckpt, stability_window=2, stability_required=2))
            self.assertTrue(clf.initialize())
            lm = HandLandmarkResult(
                valid=True,
                hand_detected=True,
                landmarks=_pointing_hand(1.0, 0.0),
                normalized_features=None,
                handedness="Right",
                handedness_score=0.95,
                timestamp_ms=1000,
                inference_latency_ms=1.0,
                feature_latency_ms=0.2,
            )
            out = clf.classify(lm, now_s=1.0)
            self.assertEqual(len(out.top3_probabilities), 3)

    def test_false_movement_intent_metrics_distinguishes_raw_vs_gated(self) -> None:
        # 2 non-movement samples: sample 0 confident false move, sample 1 low-conf false move
        probs = np.array(
            [
                [0.05, 0.05, 0.85, 0.02, 0.01, 0.01, 0.01],  # point_up conf 0.85, margin 0.80 -> gated false move
                [0.35, 0.05, 0.45, 0.05, 0.05, 0.03, 0.02],  # point_up conf 0.45 -> rejected by gate
            ],
            dtype=np.float32,
        )
        y_true = np.array([6, 0], dtype=np.int64)  # other_hand, open_palm
        res = compute_false_movement_intent_metrics(probs, y_true, min_confidence=0.75, min_margin=0.15)
        self.assertEqual(res["non_movement_support"], 2)
        self.assertEqual(res["raw_false_movement_count"], 2)
        self.assertEqual(res["gated_false_movement_count"], 1)
        self.assertAlmostEqual(res["raw_false_movement_rate"], 1.0)
        self.assertAlmostEqual(res["gated_false_movement_rate"], 0.5)

    def test_explicit_session_split_keeps_test_disjoint(self) -> None:
        pts = _pointing_hand(0.0, -1.0)
        recs = []
        for sid in ("s01", "s02", "s03"):
            recs.append(
                HandSampleRecord(
                    sample_id=f"{sid}_1",
                    gesture_label="open_palm",
                    raw_landmarks=pts,
                    normalized_features=extract_feature_vector(pts),
                    feature_schema_version="v1_wrist_l2_63d",
                    participant_id="p001",
                    session_id=sid,
                    timestamp_utc="2026-12-06T00:00:00Z",
                    timestamp_ms=100,
                    handedness="Right",
                    handedness_score=0.95,
                    image_width=640,
                    image_height=480,
                    camera_mirrored=False,
                    lighting_condition="normal_indoor",
                    distance_band="medium",
                    landmark_sha256=compute_landmark_hash(pts),
                )
            )
        splits = assign_explicit_session_splits(
            recs, train_sessions=["s01"], val_sessions=["s02"], test_sessions=["s03"]
        )
        self.assertEqual([r.session_id for r in splits["test"]], ["s03"])
        self.assertTrue(DEFAULT_SELECTED_CHECKPOINT_PATH.is_file())
        self.assertTrue(DEFAULT_V2_SELECTED_CHECKPOINT_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
