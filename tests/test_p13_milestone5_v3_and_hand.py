"""Unit tests for P13-H (GazeNet V3 & Colab V4 Pkg) and P13-I (Motion V4, Mirroring & Ambiguity Safety)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest
import zipfile

import numpy as np
import torch

from src.control.commands import WheelchairCommand
from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.hand.base import HandGestureLabel
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hand.motion_v4 import ARGUSMotionV4Hybrid, mirror_correct_landmarks
from tests.test_eye_and_gaze import _mock_face_landmarks


class TestP13Milestone5V3AndHand(unittest.TestCase):
    def test_gazenet_v3_loads_via_v3_loader_only_and_predicts(self) -> None:
        eng = GazeInferenceEngine(
            GazeInferenceConfig(backend="gazenet_v3", allow_geometric_fallback=False, cpu_threads=2)
        )
        self.assertTrue(eng.initialize())
        self.assertEqual(eng.active_backend, "gazenet_v3")
        self.assertTrue(eng.metadata.get("experimental_not_promoted"))
        self.assertNotEqual(eng.checkpoint_sha256, "none")

        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        lms = _mock_face_landmarks(iris_x_offset=0.01, iris_y_offset=-0.01, ear_height=0.024)
        geom = extract_eye_geometry(lms, image_width=640, image_height=480)
        f_res = FaceLandmarkResult(
            face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=10, inference_latency_ms=1.0
        )
        out = eng.predict(img, f_res, eye_state=EyeState.OPEN, raw_face_landmarks=lms)
        self.assertTrue(out.valid)
        self.assertEqual(out.backend_used, "gazenet_v3")
        self.assertIsNotNone(out.yaw_rad)
        self.assertIsNotNone(out.pitch_rad)

    def test_evaluate_gazenet_v3_bounded_requires_explicit_dataset_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/evaluate_gazenet_v3_bounded.py"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--dataset-dir", proc.stderr)

    def test_colab_v4_package_bundle_contains_valid_architecture(self) -> None:
        zpath = Path("exports/ARGUS_GazeNet_V4_Colab.zip")
        self.assertTrue(zpath.is_file())
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            for req in ("argus_gazenet_v4.py", "train_colab_v4.py", "ARGUS_GazeNet_V4_Colab.ipynb", "MANIFEST_V4.json"):
                self.assertIn(req, names)
            ns: dict = {}
            exec(zf.read("argus_gazenet_v4.py").decode("utf-8"), ns)
            m = ns["ARGUSGazeNetV4"]().eval()
            with torch.no_grad():
                y, lv = m.forward_with_uncertainty(torch.randn(1, 3, 64, 96), torch.randn(1, 3, 64, 96), torch.randn(1, 8))
            self.assertEqual(tuple(y.shape), (1, 2))
            self.assertEqual(tuple(lv.shape), (1, 2))

    def test_motion_v4_multi_hand_ambiguity_and_mirror_correction(self) -> None:
        # Construct canonical pointing-left skeleton
        pts = np.zeros((21, 3), dtype=np.float32)
        pts[0] = [0.50, 0.50, 0.0]
        pts[5] = [0.55, 0.45, 0.0]
        pts[6] = [0.60, 0.45, 0.0]
        pts[8] = [0.70, 0.45, 0.0]
        pts[9] = [0.52, 0.35, 0.0]
        pts[17] = [0.48, 0.40, 0.0]

        mir = pts.copy()
        mir[:, 0] = 1.0 - mir[:, 0]
        restored, handed = mirror_correct_landmarks(mir, handedness="Right", camera_mirrored=True)
        np.testing.assert_allclose(restored, pts, atol=1e-5)
        self.assertEqual(handed, "Left")

        # Multi-hand ambiguity rejected by both HandGestureClassifier and ARGUSMotionV4Hybrid
        clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
        self.assertTrue(clf.initialize())
        lm2 = HandLandmarkResult(
            hand_detected=True, valid=True, landmarks=pts, normalized_features=None,
            handedness="Left", handedness_score=0.9, timestamp_ms=50, inference_latency_ms=1.0, hand_count=2
        )
        out_c = clf.classify(lm2, now_s=1.0)
        self.assertEqual(out_c.prediction.gesture, HandGestureLabel.UNKNOWN)
        self.assertEqual(out_c.rejected_reason, "multi_hand_ambiguity_stop")

        mv4 = ARGUSMotionV4Hybrid(v2_checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH)
        self.assertTrue(mv4.initialize())
        dec = mv4.step(lm2, now_s=1.0, armed=True)
        self.assertEqual(dec.command, WheelchairCommand.STOP)
        self.assertEqual(dec.reason, "multi_hand_ambiguity_stop")


if __name__ == "__main__":
    unittest.main()
