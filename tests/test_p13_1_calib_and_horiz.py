"""Unit tests for P13.1 Tasks 1-2: Stale Calibration Refusal, Checksum Isolation & Horizontal-Only Mode."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.gaze import (
    CURRENT_GAZE_CALIBRATION_SCHEMA,
    GazeCalibrationProfile,
    GazeInferenceConfig,
    GazeInferenceEngine,
)
from src.gaze.calibration import inspect_or_quarantine_stale_calibration
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import (
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    IndependentXYRidgeCalibrator,
    evaluate_horizontal_only_reliability,
    load_screen_calibration,
    save_screen_calibration,
)


class TestP13_1CalibrationAndHorizontalOnly(unittest.TestCase):
    def test_inference_engine_refuses_silent_activation_of_stale_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stale_path = Path(td) / "stale_cal.json"
            GazeCalibrationProfile(
                mode="5_point",
                is_calibrated=True,
                center_x=0.47,
                center_y=0.38,
                img_left_threshold_x=0.41,
                img_right_threshold_x=0.53,
                up_threshold_y=0.28,
                down_threshold_y=0.48,
                calibration_schema_version="v2_head_compensated",
            ).to_json(stale_path)

            eng = GazeInferenceEngine(
                GazeInferenceConfig(backend="geometric", gaze_calibration_path=stale_path)
            )
            self.assertTrue(eng.initialize())
            self.assertFalse(eng.calibration_compatible)
            # Estimator profile MUST remain default uncalibrated (is_calibrated == False)
            self.assertFalse(eng.calibration_profile.is_calibrated)

            info = inspect_or_quarantine_stale_calibration(
                stale_path, backup_dir=Path(td) / "backups", archive_stale=True
            )
            self.assertFalse(info["compatible"])
            self.assertEqual(info["schema_version"], "v2_head_compensated")
            self.assertTrue(Path(info["backup_path"]).is_file())

    def test_load_screen_calibration_rejects_untagged_legacy_file_for_neural_hash(self) -> None:
        cal = IndependentXYRidgeCalibrator().fit(
            np.array([[-0.3, 0.0], [0.0, 0.0], [0.3, 0.0], [0.0, -0.2], [0.0, 0.2]], dtype=np.float32),
            np.array([[0.15, 0.5], [0.5, 0.5], [0.85, 0.5], [0.5, 0.15], [0.5, 0.85]], dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy_untagged.json"
            save_screen_calibration(
                p,
                cal,
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.05,
                validation_ang_deg=2.2,
                gaze_backend="gazenet_ds_cnn_onnx",
                checkpoint_sha256=None,
            )
            # When neural SHA-256 is known, legacy untagged profile without checkpoint_sha256 MUST be rejected
            self.assertIsNone(
                load_screen_calibration(
                    p,
                    expected_backend="gazenet_ds_cnn_onnx",
                    expected_checkpoint_sha256="78fe9393e6b095b815a7cfe7a72a32a1",
                )
            )

    def test_horizontal_only_validation_unlocks_independently_of_vertical_error(self) -> None:
        rng = np.random.default_rng(131)
        fit_f, fit_xy, val_f, val_xy = [], [], [], []
        for _, tx, ty in HORIZONTAL_FIT_TARGETS:
            for _ in range(6):
                fit_f.append([(tx - 0.5) * 0.65 + rng.normal(0.0, 0.01), rng.normal(0.0, 0.02)])
                fit_xy.append([tx, ty])
        for _, tx, ty in HORIZONTAL_VAL_TARGETS:
            for _ in range(4):
                val_f.append([(tx - 0.5) * 0.65 + rng.normal(0.0, 0.01), rng.normal(0.0, 0.02)])
                val_xy.append([tx, ty])

        cal = IndependentXYRidgeCalibrator().fit(np.asarray(fit_f, dtype=np.float32), np.asarray(fit_xy, dtype=np.float32))
        h_acc, h_rmse, h_ok = evaluate_horizontal_only_reliability(
            cal, np.asarray(val_f, dtype=np.float32), np.asarray(val_xy, dtype=np.float32)
        )
        self.assertTrue(h_ok)
        self.assertGreaterEqual(h_acc, 0.90)
        self.assertLessEqual(h_rmse, 0.12)

        with tempfile.TemporaryDirectory() as td:
            reg = CalibrationRegistry(Path(td))
            reg.save_profile(
                cal,
                user_id="p001",
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                checkpoint_sha256="78fe9393e6b0",
                screen_geometry="1200x900",
                recommended_mode="HORIZONTAL_ONLY",
                validation_rmse_norm=h_rmse,
                validation_ang_deg=2.5,
                horizontal_only_approved=h_ok,
                horizontal_accuracy=h_acc,
            )
            loaded = reg.load_profile(
                user_id="p001",
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                checkpoint_sha256="78fe9393e6b0",
                screen_geometry="1200x900",
            )
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertTrue(loaded["horizontal_only_approved"])
            self.assertGreaterEqual(loaded["horizontal_accuracy"], 0.90)

    def test_run_argus_onnx_startup_does_not_report_legacy_narrow_stale(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_argus.py",
                "--gaze-backend",
                "gazenet_ds_cnn_onnx",
                "--no-camera",
                "--headless",
                "--no-dashboard",
                "--max-frames",
                "2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertNotIn("NARROW_STALE", proc.stdout)


if __name__ == "__main__":
    unittest.main()
