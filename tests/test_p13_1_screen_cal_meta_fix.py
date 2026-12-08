"""Regression tests for P13.1 screen_cal_meta NameError fix, dashboard telemetry, and 16-pt calibration round-trip."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.camera import CameraFrame, CameraSource, CameraStatus
from src.gaze import CURRENT_GAZE_CALIBRATION_SCHEMA
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    compare_screen_calibrators,
    get_screen_calibration_targets,
    load_screen_calibration,
    save_screen_calibration,
    validate_calibration_diversity,
)
from src.iot.protocol import LocalIoTStateStore


class _StubCamera(CameraSource):
    """Minimal CameraSource stub producing valid black frames without hardware."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._width = width
        self._height = height
        self._opened = False
        self._frame_id = 0

    def open(self) -> bool:
        self._opened = True
        return True

    def read(self) -> CameraFrame:
        self._frame_id += 1
        return CameraFrame(
            data=np.zeros((self._height, self._width, 3), dtype=np.uint8),
            width=self._width,
            height=self._height,
            timestamp_s=time.monotonic(),
            frame_id=self._frame_id,
            status=CameraStatus.OK,
        )

    def release(self) -> None:
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened


class TestP13_1ScreenCalMetaAnd16PtFix(unittest.TestCase):
    def test_run_argus_uncalibrated_startup_with_dashboard_records_telemetry_without_nameerror(self) -> None:
        from scripts.run_argus import run_argus

        for backend in ("geometric", "gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx"):
            for no_cam in (True, False):
                with tempfile.TemporaryDirectory() as td:
                    db_p = Path(td) / "care.db"
                    captured_payloads = []
                    orig_record = LocalIoTStateStore.record_heartbeat

                    def _spy_record(store_self, payload, *, now_s=None):
                        captured_payloads.append(dict(payload))
                        return orig_record(store_self, payload, now_s=now_s)

                    args = argparse.Namespace(
                        profile="desktop",
                        mode="communication",
                        config=Path("configs/pi4_deployment.json"),
                        communication_only=False,
                        layout="focus4",
                        scan_seconds=4.5,
                        no_auto_scan=False,
                        full_ui=False,
                        no_camera=no_cam,
                        fullscreen=False,
                        window_width=1200,
                        window_height=900,
                        dashboard=True,
                        no_dashboard=False,
                        dashboard_port=0,
                        lan=False,
                        auth_token=None,
                        tls_cert=None,
                        tls_key=None,
                        db_path=db_p,
                        gaze_backend=backend,
                        gazenet_checkpoint=None,
                        allow_geometric_fallback=False,
                        threads=2,
                        hand_model=Path("models/hand_v2/hand_mlp_v2_selected.pt"),
                        dwell_seconds=1.5,
                        calib_points=16,
                        horizontal_calib=False,
                        tts=False,
                        demo=False,
                        guided_hand=False,
                        headless=True,
                        max_frames=3,
                    )
                    cal_dir = Path(td) / "gaze_cal"
                    cal_dir.mkdir(parents=True, exist_ok=True)
                    with (
                        patch.object(LocalIoTStateStore, "record_heartbeat", autospec=True, side_effect=_spy_record),
                        patch("scripts.run_argus.CalibrationRegistry", return_value=CalibrationRegistry(cal_dir / "registry")),
                        patch(
                            "scripts.run_argus.screen_calibration_path_for_backend",
                            side_effect=lambda b: cal_dir / f"screen_calibration_{b}.json",
                        ),
                    ):
                        rc = run_argus(args, camera=None if no_cam else _StubCamera())
                    self.assertEqual(rc, 0)
                    self.assertTrue(db_p.is_file())
                    self.assertGreaterEqual(len(captured_payloads), 1)
                    self.assertEqual(captured_payloads[-1]["calibration_mode"], "UNCALIBRATED")
                    self.assertEqual(captured_payloads[-1]["actual_motor_command"], "STOP")

    def test_16_point_calibration_persists_and_reloads_without_stale_schema_error(self) -> None:
        rng = np.random.default_rng(1616)
        grid = get_screen_calibration_targets(16, randomize=False)
        self.assertEqual(len(grid), 16)
        self.assertEqual(len(SIXTEEN_POINT_SCREEN_TARGETS), 16)

        fit_f, fit_xy, val_f, val_xy = [], [], [], []
        for _, tx, ty in grid:
            for _ in range(4):
                fx = (tx - 0.5) * 0.65 + rng.normal(0.0, 0.006)
                fy = (ty - 0.5) * 0.45 + rng.normal(0.0, 0.005)
                fit_f.append([fx, fy, rng.normal(0.0, 0.02), (ty - 0.5) * 0.06, fx * 0.9, fy * 0.9, 0.0])
                fit_xy.append([tx, ty])
        for _, tx, ty in INDEPENDENT_VALIDATION_TARGETS:
            for _ in range(3):
                fx = (tx - 0.5) * 0.65 + rng.normal(0.0, 0.006)
                fy = (ty - 0.5) * 0.45 + rng.normal(0.0, 0.005)
                val_f.append([fx, fy, rng.normal(0.0, 0.02), (ty - 0.5) * 0.06, fx * 0.9, fy * 0.9, 0.0])
                val_xy.append([tx, ty])

        fy_arr = np.asarray(fit_f, dtype=np.float32)
        fxy_arr = np.asarray(fit_xy, dtype=np.float32)
        vy_arr = np.asarray(val_f, dtype=np.float32)
        vxy_arr = np.asarray(val_xy, dtype=np.float32)

        div_ok, _, _, cov, reasons = validate_calibration_diversity(fy_arr, fxy_arr, expected_targets_count=16)
        self.assertTrue(div_ok, reasons)
        self.assertAlmostEqual(cov, 1.0, places=3)

        comp = compare_screen_calibrators(
            fy_arr, fxy_arr, vy_arr, vxy_arr, gaze_backend="gazenet_ds_cnn_onnx", min_mlp_samples=999
        )
        self.assertEqual(comp["recommended_mode"], "CONTINUOUS_CURSOR")
        cal_obj = comp["calibrator_object"]
        best_m = comp["best_metrics"]
        sha = "78fe9393e6b095b815a7cfe7a72a32a1"

        with tempfile.TemporaryDirectory() as td:
            reg = CalibrationRegistry(Path(td) / "registry")
            flat_p = Path(td) / "screen_cal_16.json"
            reg.save_profile(
                cal_obj,
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                checkpoint_sha256=sha,
                screen_geometry="1200x900",
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=best_m.screen_rmse_norm,
                validation_ang_deg=best_m.estimated_angular_error_deg,
                calibration_v4_metrics=comp["calibration_v4_summary"],
            )
            save_screen_calibration(
                flat_p,
                cal_obj,
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=best_m.screen_rmse_norm,
                validation_ang_deg=best_m.estimated_angular_error_deg,
                gaze_backend="gazenet_ds_cnn_onnx",
                display_size=(1200, 900),
                checkpoint_sha256=sha,
                calibration_v4_metrics=comp["calibration_v4_summary"],
            )

            reloaded_reg = reg.load_profile(
                gaze_backend="gazenet_ds_cnn_onnx",
                camera_signature="640x480_MJPG",
                checkpoint_sha256=sha,
                screen_geometry="1200x900",
            )
            self.assertIsNotNone(reloaded_reg)
            assert reloaded_reg is not None
            self.assertEqual(reloaded_reg["schema_version"], CURRENT_GAZE_CALIBRATION_SCHEMA)
            self.assertEqual(reloaded_reg["recommended_mode"], "CONTINUOUS_CURSOR")
            self.assertEqual(reloaded_reg["checkpoint_sha256"], sha)

            reloaded_flat = load_screen_calibration(
                flat_p,
                require_current_schema=True,
                expected_backend="gazenet_ds_cnn_onnx",
                expected_checkpoint_sha256=sha,
            )
            self.assertIsNotNone(reloaded_flat)
            assert reloaded_flat is not None
            self.assertEqual(reloaded_flat["schema_version"], CURRENT_GAZE_CALIBRATION_SCHEMA)

    def test_run_argus_cli_dashboard_telemetry_smoke_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "smoke.db"
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_argus.py",
                    "--gaze-backend",
                    "gazenet_ds_cnn_onnx",
                    "--calib-points",
                    "16",
                    "--no-camera",
                    "--headless",
                    "--dashboard-port",
                    "0",
                    "--db-path",
                    str(db_p),
                    "--max-frames",
                    "4",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertNotIn("NameError", proc.stderr)
            self.assertNotIn("screen_cal_meta", proc.stderr)
            self.assertIn('"physical_motor_command": "STOP"', proc.stdout)


if __name__ == "__main__":
    unittest.main()
