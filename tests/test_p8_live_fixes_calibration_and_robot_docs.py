"""Regression tests for NRL_ARGUS P8 live fixes, screen calibration, and robot docs."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus
from src.control import WheelchairCommand
from src.gaze import (
    CURRENT_GAZE_CALIBRATION_SCHEMA,
    GazeCalibrationProfile,
    GazeCalibrator,
    assess_calibration_quality,
    is_current_canthal_calibration,
)
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    RidgeScreenCalibrator,
    aggregate_calibration_samples,
    compare_screen_calibrators,
    load_screen_calibration,
    save_screen_calibration,
    snap_to_four_quadrant_tile,
)
from src.hand import HandGestureLabel, HandPrediction
from src.iot import PatientCommunicationController
from src.runtime import AppMode, CentralApplicationController


def _dummy_cam_frame(ts: float, frame_id: int = 1) -> CameraFrame:
    return CameraFrame(
        data=np.zeros((120, 160, 3), dtype=np.uint8),
        width=160,
        height=120,
        timestamp_s=ts,
        frame_id=frame_id,
        status=CameraStatus.OK,
    )


class TestP8LiveFixesCalibrationAndDocs(unittest.TestCase):
    def test_f2_hand_ai_not_shadowed_by_ui_mouse_flag_and_switch_resets(self) -> None:
        ctrl = CentralApplicationController(
            patient_ui=PatientCommunicationController(simple_mode=True),
            communication_only=False,
        )
        ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=1.0)
        self.assertTrue(ctrl.arm_mobility(now_s=1.1))

        # Feed sustained POINT_UP with is_diagnostic_mouse=True (simulating F1 UI toggle left on)
        # while keyboard_sim_cmd=None (real AI mobility input active): must NOT shadow hand!
        cmd_seen = WheelchairCommand.STOP
        for i in range(8):
            t = 1.2 + i * 0.06
            hp = HandPrediction(
                gesture=HandGestureLabel.POINT_UP,
                confidence=0.92,
                timestamp_s=t,
                hand_detected=True,
                valid=True,
            )
            _, sim_state = ctrl.step(
                frame=_dummy_cam_frame(t, i + 1),
                hand_prediction=hp,
                hand_model_available=True,
                cursor_xy=(0.5, 0.5),
                tracking_state="ACTIVE",
                dt_s=0.06,
                now_s=t,
                keyboard_sim_cmd=None,
                is_diagnostic_mouse=True,
            )
            cmd_seen = sim_state.active_command

        self.assertEqual(cmd_seen, WheelchairCommand.FORWARD)
        self.assertFalse(ctrl.diagnostic_input_active)
        self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)

        # Keyboard fallback flips diagnostic_input_active=True, switch_mode must clear it
        ctrl.step(
            frame=_dummy_cam_frame(2.0, 20),
            hand_prediction=None,
            hand_model_available=True,
            dt_s=0.05,
            now_s=2.0,
            keyboard_sim_cmd=WheelchairCommand.FORWARD,
            is_diagnostic_mouse=False,
        )
        self.assertTrue(ctrl.diagnostic_input_active)
        ctrl.switch_mode(AppMode.COMMUNICATION, now_s=2.1)
        self.assertFalse(ctrl.diagnostic_input_active)
        self.assertEqual(ctrl.simulator.mode, "AI_HAND_ONLY")

    def test_v3_canthal_schema_flags_pre_v3_stale_profile(self) -> None:
        old_v2 = GazeCalibrationProfile(
            mode="5_point",
            is_calibrated=True,
            center_x=0.50,
            center_y=0.38,
            img_left_threshold_x=0.47,
            img_right_threshold_x=0.53,
            up_threshold_y=0.26,
            down_threshold_y=0.50,
            calibration_schema_version="v2_head_compensated",
        )
        self.assertFalse(is_current_canthal_calibration(old_v2))
        diag_old = assess_calibration_quality(old_v2)
        self.assertTrue(diag_old["schema_stale"])

        cal = GazeCalibrator(mode="5_point")
        coords_by_target = {
            "CENTER": (0.50, 0.50),
            "USER_LEFT": (0.56, 0.50),
            "USER_RIGHT": (0.44, 0.50),
            "UP": (0.50, 0.43),
            "DOWN": (0.50, 0.57),
        }
        while cal.current_target is not None:
            tname = cal.current_target[0]
            ix, iy = coords_by_target[tname]
            for _ in range(5):
                cal.add_sample(tname, iris_rel_x=ix, iris_rel_y=iy, ear=0.32)
            cal.advance_target()
        prof = cal.finalize()
        self.assertEqual(prof.calibration_schema_version, CURRENT_GAZE_CALIBRATION_SCHEMA)
        self.assertTrue(is_current_canthal_calibration(prof))
        self.assertFalse(assess_calibration_quality(prof)["schema_stale"])

    def test_standardized_ridge_small_gaze_range_outliers_persistence_and_4quad_fallback(self) -> None:
        # Realistic narrow webcam eye yaw/pitch sweep (~ +/- 0.03 rad) + slight quadratic warp + 1 blink outlier
        fit_yp = []
        fit_xy = []
        for idx, (_, tx, ty) in enumerate(NINE_POINT_SCREEN_TARGETS):
            y_true = (0.5 - tx) * 0.075 + 0.002 * ((ty - 0.5) ** 2)
            p_true = (0.5 - ty) * 0.060
            for k in range(8):
                # Inject one corrupted blink/saccade outlier on first dot
                if idx == 0 and k == 0:
                    fit_yp.append((0.35, -0.35))
                else:
                    fit_yp.append((y_true + (k - 3.5) * 0.0002, p_true - (k - 3.5) * 0.0002))
                fit_xy.append((tx, ty))

        val_yp = []
        val_xy = []
        for _, tx, ty in INDEPENDENT_VALIDATION_TARGETS:
            y_true = (0.5 - tx) * 0.075 + 0.002 * ((ty - 0.5) ** 2)
            p_true = (0.5 - ty) * 0.060
            for k in range(6):
                val_yp.append((y_true, p_true))
                val_xy.append((tx, ty))

        clean_yp, clean_xy, rejected = aggregate_calibration_samples(fit_yp, fit_xy)
        self.assertGreaterEqual(rejected, 1)

        comp = compare_screen_calibrators(clean_yp, clean_xy, np.array(val_yp), np.array(val_xy))
        self.assertEqual(comp["recommended_mode"], "CONTINUOUS_CURSOR")
        best_m = comp["ridge_metrics"] if comp["selected_calibrator"] == "ridge_regression" else comp["learned_metrics"]
        self.assertLess(best_m.screen_rmse_norm, 0.04)

        with tempfile.TemporaryDirectory() as tmp:
            save_p = Path(tmp) / "screen_calibration.json"
            save_screen_calibration(
                save_p,
                comp["calibrator_object"],
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=best_m.screen_rmse_norm,
                validation_ang_deg=best_m.estimated_angular_error_deg,
                discrete_fallback_enabled=False,
            )
            loaded = load_screen_calibration(save_p, require_current_schema=True)
            self.assertIsNotNone(loaded)
            pred = loaded["calibrator"].predict(np.array([[0.0, 0.0]], dtype=np.float32))[0]
            self.assertTrue(0.35 <= float(pred[0]) <= 0.65)
            self.assertTrue(0.35 <= float(pred[1]) <= 0.65)

        self.assertEqual(snap_to_four_quadrant_tile((0.2, 0.2))[0], "Water")
        self.assertEqual(snap_to_four_quadrant_tile((0.8, 0.2))[0], "Meal")
        self.assertEqual(snap_to_four_quadrant_tile((0.2, 0.8))[0], "Washroom")
        self.assertEqual(snap_to_four_quadrant_tile((0.8, 0.8))[0], "Help")

    def test_standalone_live_tools_headless_smoke(self) -> None:
        for script in ("scripts/run_hand_simulator_live.py", "scripts/run_eye_diagnostic.py"):
            proc = subprocess.run(
                [sys.executable, script, "--no-camera", "--headless", "--max-frames", "2"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script} stderr: {proc.stderr}")

    def test_robot_doc_and_experimental_v3_artifacts(self) -> None:
        doc = Path("docs/MINIATURE_ROBOT_INTEGRATION.md").read_text(encoding="utf-8")
        for kw in ("nrl_argus_uart_v1", "115200", "CRC", "NC", "watchdog", "Not provided", "STOP"):
            self.assertIn(kw, doc)

        self.assertTrue(Path("models/hand_v2/hand_mlp_v2_selected.pt").is_file())
        self.assertTrue(Path("models/hand_v3/hand_mlp_v3_exp.pt").is_file())
        rep_v3 = json.loads(Path("reports/hand_v3_dev_experiment.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_v3["promoted_as_default"])
        self.assertEqual(rep_v3["reserved_test_excluded"], "20261206_s06")

        self.assertTrue(Path("models/gaze_net_exp/argus_gazenet_ds_cnn_exp.pt").is_file())
        rep_gn = json.loads(Path("reports/gazenet_cpu_experiment_2250.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_gn["default_gaze_backend_changed"])
        self.assertLessEqual(rep_gn["epochs_run"], 5)
        self.assertEqual(rep_gn["preprocessing"]["accepted_samples"], 2250)


if __name__ == "__main__":
    unittest.main()
