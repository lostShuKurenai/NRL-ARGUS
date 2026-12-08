"""Unit tests for P2.3-P2.6 feature schemas, dataset splits, training, and classifier."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.collect_hand_dataset import resolve_session_paths
from src.camera import CameraFrame, CameraStatus
from src.hand.base import HandGestureLabel
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.dataset import (
    TRAINABLE_GESTURE_CLASSES,
    assign_grouped_splits,
    compute_landmark_hash,
    export_prepared_dataset,
    load_raw_sessions,
)
from src.hand.geometry_features import (
    SCHEMA_V1_63D,
    SCHEMA_V2_GEOM_84D,
    SCHEMA_V2_GEOM_HANDEDNESS_86D,
    compute_84d_geometry_features,
    compute_86d_features,
    extract_feature_vector,
)
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import HandGestureMLP, HandModelConfig, load_hand_checkpoint, save_hand_checkpoint
from src.hand.training import TrainingConfig, compare_feature_schemas, evaluate_checkpoint


def _pointing_hand(dx: float, dy: float, dz: float = -0.02) -> np.ndarray:
    """Create a deterministic 21x3 pointing hand geometry in normalized image coords."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.5, 0.0]
    # Curled non-index fingers near palm center
    for idx in range(1, 21):
        if idx not in (5, 6, 7, 8):
            pts[idx] = [0.5 + 0.01 * ((idx % 4) - 1), 0.52 + 0.01 * (idx // 5), 0.01]
    # Extended index finger in requested direction (dx, dy)
    for step, idx in enumerate((5, 6, 7, 8), start=1):
        pts[idx] = [0.5 + dx * step * 0.05, 0.5 + dy * step * 0.05, dz * step]
    return pts


class TestGeometryFeaturesAndDataset(unittest.TestCase):
    """Verify 63D/84D/86D schemas, directional preservation, validation & grouped splits."""

    def test_feature_schemas_shapes_and_direction_preservation(self) -> None:
        up = _pointing_hand(0.0, -1.0)
        down = _pointing_hand(0.0, 1.0)
        # User-relative unmirrored camera: user physical LEFT -> +x; physical RIGHT -> -x.
        user_left = _pointing_hand(1.0, 0.0)
        user_right = _pointing_hand(-1.0, 0.0)

        f63 = extract_feature_vector(up, SCHEMA_V1_63D)
        f84_up = compute_84d_geometry_features(up, image_width=640, image_height=480)
        f84_down = compute_84d_geometry_features(down, image_width=640, image_height=480)
        f84_left = compute_84d_geometry_features(user_left, image_width=640, image_height=480)
        f84_right = compute_84d_geometry_features(user_right, image_width=640, image_height=480)
        f86 = compute_86d_features(up, handedness="Right", image_width=640, image_height=480)

        self.assertEqual(f63.shape, (63,))
        self.assertEqual(f84_up.shape, (84,))
        self.assertEqual(f86.shape, (86,))
        np.testing.assert_array_equal(f86[84:], np.array([0.0, 1.0], dtype=np.float32))

        # Index direction unit vector (dims 78:81) must distinguish all 4 directions.
        self.assertLess(f84_up[79], -0.8)    # UP -> negative image Y
        self.assertGreater(f84_down[79], 0.8)  # DOWN -> positive image Y
        self.assertGreater(f84_left[78], 0.8)  # User physical LEFT -> +x
        self.assertLess(f84_right[78], -0.8)   # User physical RIGHT -> -x

    def test_rejects_degenerate_and_non_finite_features(self) -> None:
        stacked = np.full((21, 3), 0.5, dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_84d_geometry_features(stacked)
        bad_nan = _pointing_hand(0.0, -1.0)
        bad_nan[3, 1] = float("nan")
        with self.assertRaises(ValueError):
            compute_86d_features(bad_nan, handedness="Left")

    def test_existing_session_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sdir, _, jsonl, _ = resolve_session_paths(
                root, "p001", "s01", resume=False, overwrite=False
            )
            sdir.mkdir(parents=True, exist_ok=True)
            jsonl.write_text("{}\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                resolve_session_paths(root, "p001", "s01", resume=False, overwrite=False)

            _, _, _, count = resolve_session_paths(
                root, "p001", "s01", resume=True, overwrite=False
            )
            self.assertEqual(count, 1)

    def test_dataset_validation_dedup_and_grouped_splits_prevent_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir) / "raw"
            proc_root = Path(tmpdir) / "processed"

            # Create 6 sessions across 2 participants -> session-grouped 4/1/1 split.
            for s_idx in range(6):
                pid = "p001" if s_idx < 3 else "p002"
                sid = f"20261206_s0{s_idx+1}"
                sdir = raw_root / pid / sid
                sdir.mkdir(parents=True, exist_ok=True)
                lines = []
                for c_idx, label in enumerate(TRAINABLE_GESTURE_CLASSES):
                    angle = (c_idx + 1) * 0.4 + s_idx * 0.01
                    pts = _pointing_hand(np.cos(angle), np.sin(angle))
                    feat63 = extract_feature_vector(pts, SCHEMA_V1_63D)
                    rec = {
                        "sample_id": f"{sid}_{c_idx}",
                        "gesture_label": label,
                        "feature_schema_version": SCHEMA_V1_63D,
                        "raw_landmarks": pts.tolist(),
                        "normalized_features": feat63.tolist(),
                        "participant_id": pid,
                        "session_id": sid,
                        "timestamp_utc": "2026-12-06T00:00:00Z",
                        "timestamp_ms": (c_idx + 1) * 200,
                        "handedness": "Right" if c_idx % 2 == 0 else "Left",
                        "handedness_score": 0.95,
                        "image_width": 640,
                        "image_height": 480,
                        "camera_mirrored": False,
                        "lighting_condition": "normal_indoor",
                        "distance_band": "medium",
                        "valid": True,
                        "landmark_sha256": compute_landmark_hash(pts),
                    }
                    lines.append(json.dumps(rec))

                # Inject an invalid no_hand sample and an exact duplicate into session 1
                if s_idx == 0:
                    bad_rec = json.loads(lines[0])
                    bad_rec["gesture_label"] = "no_hand"
                    lines.append(json.dumps(bad_rec))
                    lines.append(lines[0])  # Exact duplicate

                (sdir / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            manifest = export_prepared_dataset(raw_root, proc_root, seed=42)
            self.assertEqual(manifest["diagnostics"]["accepted_samples"], 42)
            self.assertEqual(manifest["diagnostics"]["rejected_samples"], 2)
            self.assertEqual(manifest["diagnostics"]["exact_duplicates_dropped"], 1)

            splits = manifest["splits"]
            self.assertEqual(len(splits["train"]["sessions"]), 4)
            self.assertEqual(len(splits["val"]["sessions"]), 1)
            self.assertEqual(len(splits["test"]["sessions"]), 1)

            tr_s = set(splits["train"]["sessions"])
            va_s = set(splits["val"]["sessions"])
            te_s = set(splits["test"]["sessions"])
            self.assertTrue(tr_s.isdisjoint(va_s))
            self.assertTrue(tr_s.isdisjoint(te_s))
            self.assertTrue(va_s.isdisjoint(te_s))

            # Verify participant-grouped splitting activates when >= 3 participants exist.
            recs, _ = load_raw_sessions(raw_root)
            multi_p_recs = []
            for idx, r in enumerate(recs[:9]):
                from dataclasses import replace

                multi_p_recs.append(replace(r, participant_id=f"p{idx % 3}", session_id=f"s{idx}"))
            p_splits = assign_grouped_splits(multi_p_recs, seed=42)
            tr_p = {r.participant_id for r in p_splits["train"]}
            va_p = {r.participant_id for r in p_splits["val"]}
            te_p = {r.participant_id for r in p_splits["test"]}
            self.assertTrue(tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p))


class TestPyTorchPipelineAndLiveClassifier(unittest.TestCase):
    """Verify training mechanics, checkpoint validation, and rejection behavior."""

    def test_training_schema_comparison_and_checkpoint_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir) / "raw"
            proc_root = Path(tmpdir) / "processed"
            models_dir = Path(tmpdir) / "models"

            # Minimal 6-session dataset purely to exercise PyTorch pipeline mechanics.
            for s_idx in range(6):
                sdir = raw_root / "p001" / f"s0{s_idx+1}"
                sdir.mkdir(parents=True, exist_ok=True)
                lines = []
                seq = 0
                for rep in range(3):
                    for c_idx, label in enumerate(TRAINABLE_GESTURE_CLASSES):
                        seq += 1
                        ang = c_idx * 0.8 + 0.02 * rep + 0.005 * s_idx
                        pts = _pointing_hand(np.cos(ang), np.sin(ang), dz=-0.02 - 0.002 * rep)
                        rec = {
                            "sample_id": f"s0{s_idx+1}_{seq}",
                            "gesture_label": label,
                            "feature_schema_version": SCHEMA_V1_63D,
                            "raw_landmarks": pts.tolist(),
                            "normalized_features": extract_feature_vector(pts, SCHEMA_V1_63D).tolist(),
                            "participant_id": "p001",
                            "session_id": f"s0{s_idx+1}",
                            "timestamp_utc": "2026-12-06T00:00:00Z",
                            "timestamp_ms": seq * 200,
                            "handedness": "Right",
                            "handedness_score": 0.95,
                            "image_width": 640,
                            "image_height": 480,
                            "camera_mirrored": False,
                            "lighting_condition": "normal_indoor",
                            "distance_band": "medium",
                            "valid": True,
                            "landmark_sha256": compute_landmark_hash(pts),
                        }
                        lines.append(json.dumps(rec))
                (sdir / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            export_prepared_dataset(raw_root, proc_root, seed=42)
            comp = compare_feature_schemas(
                proc_root,
                models_dir,
                config=TrainingConfig(epochs=5, batch_size=16, patience=3),
            )
            selected_ckpt = Path(comp["selected_checkpoint"])
            self.assertTrue(selected_ckpt.is_file())

            # Metadata mismatch must raise ValueError
            with self.assertRaises(ValueError):
                load_hand_checkpoint(selected_ckpt, expected_schema_version="nonexistent_schema")

            # Evaluate on untouched test array
            sel_schema = comp["selected_schema"]
            data = np.load(proc_root / f"dataset_{sel_schema}.npz", allow_pickle=False)
            eval_rep = evaluate_checkpoint(selected_ckpt, data["X_test"], data["y_test"])
            self.assertIn("macro_f1", eval_rep["metrics"])
            self.assertIn("confusion_matrix", eval_rep["metrics"])

    def test_live_classifier_missing_model_rejection_and_tracking_loss(self) -> None:
        missing_cls = HandGestureClassifier(
            HandClassifierConfig(checkpoint_path=Path("models/hand/missing_ckpt.pt"))
        )
        self.assertFalse(missing_cls.initialize())
        self.assertFalse(missing_cls.is_ready)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "test_ckpt.pt"
            model = HandGestureMLP(HandModelConfig(input_dim=63, hidden_dims=(128, 64), num_classes=7))
            # Force deterministic strong logit for index 2 ("point_up") when inputs are positive
            with np.errstate(all="ignore"):
                import torch

                for p in model.parameters():
                    p.data.zero_()
                model.network[-1].bias.data[2] = 5.0
            save_hand_checkpoint(
                ckpt,
                model=model,
                feature_schema_version=SCHEMA_V1_63D,
                min_confidence=0.75,
                min_margin=0.15,
            )

            cls = HandGestureClassifier(
                HandClassifierConfig(
                    checkpoint_path=ckpt,
                    stability_window=3,
                    stability_required=2,
                    max_prediction_age_s=0.5,
                )
            )
            self.assertTrue(cls.initialize())

            pts = _pointing_hand(0.0, -1.0)
            lm_res = HandLandmarkResult(
                hand_detected=True,
                valid=True,
                landmarks=pts,
                normalized_features=extract_feature_vector(pts, SCHEMA_V1_63D),
                handedness="Right",
                handedness_score=0.95,
                timestamp_ms=10000,
                inference_latency_ms=10.0,
            )

            # Frame 1: awaiting stability -> UNKNOWN
            out1 = cls.classify(lm_res, now_s=10.05)
            self.assertEqual(out1.stable_label, HandGestureLabel.UNKNOWN)
            self.assertEqual(out1.rejected_reason, "awaiting_temporal_stability")

            # Frame 2: reaches 2 matching frames -> stable POINT_UP
            out2 = cls.classify(lm_res, now_s=10.10)
            self.assertEqual(out2.stable_label, HandGestureLabel.POINT_UP)

            # Tracking loss (NO_HAND) must immediately clear temporal history!
            no_hand = HandLandmarkResult(
                hand_detected=False,
                valid=True,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=10150,
                inference_latency_ms=8.0,
            )
            out_loss = cls.classify(no_hand, now_s=10.15)
            self.assertEqual(out_loss.stable_label, HandGestureLabel.NO_HAND)

            # Reacquisition frame 1 must start fresh (awaiting stability, NOT reusing prior history)
            out_reacq = cls.classify(lm_res, now_s=10.20)
            self.assertEqual(out_reacq.stable_label, HandGestureLabel.UNKNOWN)

            # Stale prediction rejection
            out_stale = cls.classify(lm_res, now_s=15.0)
            self.assertEqual(out_stale.stable_label, HandGestureLabel.UNKNOWN)
            self.assertEqual(out_stale.rejected_reason, "stale_prediction")

            # Low confidence rejection when logits are uniform
            model_flat = HandGestureMLP(HandModelConfig(input_dim=63))
            import torch

            for p in model_flat.parameters():
                p.data.zero_()
            save_hand_checkpoint(ckpt, model=model_flat, feature_schema_version=SCHEMA_V1_63D)
            cls_flat = HandGestureClassifier(HandClassifierConfig(checkpoint_path=ckpt))
            cls_flat.initialize()
            out_low = cls_flat.classify(lm_res, now_s=10.05)
            self.assertEqual(out_low.stable_label, HandGestureLabel.UNKNOWN)
            self.assertIn("low_confidence", out_low.rejected_reason or "")


if __name__ == "__main__":
    unittest.main()
