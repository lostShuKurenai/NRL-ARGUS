"""P6 fault-injection, role-isolation, SQLite persistence, demo, and GazeNet import tests."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import torch

from src.camera.base import CameraFrame, CameraStatus
from src.control import WheelchairCommand
from src.fusion import SystemState
from src.gaze import (
    GazeCalibrationProfile,
    GazeInferenceConfig,
    GazeInferenceEngine,
    import_colab_gazenet_bundle,
    validate_pytorch_gazenet_checkpoint,
)
from src.gaze.gaze_net import ARGUSGazeNet, ARGUSGazeNetConfig, save_gazenet_checkpoint
from src.hand import HandGestureLabel, HandPrediction
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.iot import CaregiverDashboardServer, LocalIoTStateStore, PatientCommunicationController
from src.runtime import AppMode, CentralApplicationController, StartupHealthReport
from src.runtime.demo import run_competition_demo_sequence
from src.runtime.unified_ui import hit_test_nav_tab, render_unified_argus_frame


def _frame(ts: float, fid: int = 1) -> CameraFrame:
    return CameraFrame(
        data=np.full((480, 640, 3), 120, dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=fid,
        status=CameraStatus.OK,
    )


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=2.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


class TestP6UnifiedReliabilityAndFaults(unittest.TestCase):
    """Covers Task 4 role isolation, Task 6 SQLite, Task 8 16 faults, Task 10 demo, Task 11 import."""

    def test_role_isolation_eyes_blinks_comm_never_authorize_mobility(self) -> None:
        ctrl = CentralApplicationController()
        ctrl.switch_mode(AppMode.COMMUNICATION, now_s=1.0)
        water_btn = ctrl.patient_ui.buttons[0]
        wxy = (0.5 * (water_btn.x1 + water_btn.x2), 0.5 * (water_btn.y1 + water_btn.y2))

        # Arbitrary gaze movements, dwell requests, and valid hand gestures inside COMMUNICATION stay DISARMED+STOP
        dec, sim_s = ctrl.step(
            frame=_frame(2.0),
            hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.99, 2.0),
            hand_model_available=True,
            cursor_xy=wxy,
            tracking_state="ACTIVE",
            dt_s=1.6,
            now_s=2.0,
        )
        self.assertEqual(dec.state, SystemState.DISARMED)
        self.assertFalse(sim_s.simulated_armed)
        self.assertEqual(sim_s.active_command, WheelchairCommand.STOP)
        self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)

        # Communication-only profile rejects switching to MOBILITY_SIM or arming
        comm_only = CentralApplicationController(communication_only=True)
        self.assertFalse(comm_only.switch_mode(AppMode.MOBILITY_SIM, now_s=1.0))
        self.assertFalse(comm_only.arm_mobility(now_s=1.1))
        self.assertEqual(comm_only.app_mode, AppMode.COMMUNICATION)

    def test_faults_missing_corrupt_stale_nan_and_camera_disconnect_reconnect(self) -> None:
        # Faults 3 & 4 & 5: Missing hand checkpoint, missing gaze checkpoint, corrupt gaze metadata
        missing_hand = HandGestureClassifier(HandClassifierConfig(checkpoint_path=Path("models/hand_v2/missing.pt")))
        self.assertFalse(missing_hand.initialize())

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_pt = Path(tmpdir) / "corrupt_gazenet.pt"
            torch.save({"format_version": "wrong_ver", "state_dict": {}, "config": {}}, bad_pt)
            eng_corrupt = GazeInferenceEngine(
                GazeInferenceConfig(backend="pytorch", checkpoint_path=bad_pt, allow_geometric_fallback=True)
            )
            self.assertTrue(eng_corrupt.initialize())
            self.assertTrue(eng_corrupt.fallback_active)
            self.assertEqual(eng_corrupt.active_backend, "geometric")

            val_rep = validate_pytorch_gazenet_checkpoint(bad_pt)
            self.assertFalse(val_rep.valid)

            # Fault 6: Invalid calibration rejected cleanly
            bad_cal = Path(tmpdir) / "bad_cal.json"
            bad_cal.write_text(
                json.dumps({"is_calibrated": True, "center_x": 0.5, "img_left_threshold_x": 0.6, "img_right_threshold_x": 0.4}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                GazeCalibrationProfile.from_json(bad_cal)

        # Faults 1, 2, 7, 8, 9, 10, 11, 15, 16 on CentralApplicationController
        ctrl = CentralApplicationController()
        # Fault 1: Missing camera -> latches FAULT + STOP & zero dwell until explicit fault clear
        ctrl.step(frame=None, dt_s=0.1, now_s=1.0)
        self.assertEqual(ctrl.patient_ui.dwell_elapsed_s, 0.0)
        self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)
        self.assertEqual(ctrl.state_machine.state, SystemState.FAULT)
        self.assertTrue(ctrl.state_machine.clear_fault(now_s=1.1))
        self.assertEqual(ctrl.state_machine.state, SystemState.DISARMED)

        # Fault 10 & 11: Natural blink holds; tracking loss cancels dwell cleanly
        btn = ctrl.patient_ui.buttons[0]
        bxy = (0.5 * (btn.x1 + btn.x2), 0.5 * (btn.y1 + btn.y2))
        ctrl.step(frame=_frame(2.0), cursor_xy=bxy, tracking_state="ACTIVE", dt_s=0.7, now_s=2.0)
        saved_dwell = ctrl.patient_ui.dwell_elapsed_s
        ctrl.step(frame=_frame(2.1), cursor_xy=bxy, tracking_state="BLINK_HOLD", dt_s=0.5, now_s=2.1)
        self.assertEqual(ctrl.patient_ui.dwell_elapsed_s, saved_dwell)
        ctrl.step(frame=_frame(2.2), cursor_xy=None, tracking_state="TRACKING_LOST", dt_s=0.1, now_s=2.2)
        self.assertEqual(ctrl.patient_ui.dwell_elapsed_s, 0.0)

        # Fault 9: Rapid mode switching clears movement and never auto-arms
        self.assertTrue(ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=3.0))
        self.assertFalse(ctrl.last_sim_state.simulated_armed)
        self.assertTrue(ctrl.arm_mobility(now_s=3.1))

        # Fault 7 & 8: Stale hand prediction & NaN/Inf confidences -> STOP
        _, sim_stale = ctrl.step(
            frame=_frame(5.0),
            hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, timestamp_s=1.0),
            hand_model_available=True,
            dt_s=0.05,
            now_s=5.0,
        )
        self.assertEqual(sim_stale.active_command, WheelchairCommand.STOP)

        for bad_conf in (float("nan"), float("inf"), -0.2, 1.5):
            _, sim_nan = ctrl.step(
                frame=_frame(5.1),
                hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, bad_conf, timestamp_s=5.1),
                hand_model_available=True,
                dt_s=0.05,
                now_s=5.1,
            )
            self.assertEqual(sim_nan.active_command, WheelchairCommand.STOP)

        # Move forward validly then inject Fault 2 (camera disconnect + recovery does NOT auto-resume!)
        ctrl.step(frame=_frame(6.0), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 6.0), hand_model_available=True, dt_s=0.05, now_s=6.0)
        ctrl.step(frame=_frame(6.3), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 6.3), hand_model_available=True, dt_s=0.05, now_s=6.3)
        self.assertEqual(ctrl.last_sim_state.active_command, WheelchairCommand.FORWARD)

        # Disconnect cancels simulation and disarms
        _, sim_disc = ctrl.step(frame=None, dt_s=0.05, now_s=6.4)
        self.assertEqual(sim_disc.active_command, WheelchairCommand.STOP)
        self.assertFalse(sim_disc.simulated_armed)

        # Reconnect + prolonged gesture must NOT auto-resume movement without explicit fault clear + re-arm
        _, sim_rec1 = ctrl.step(frame=_frame(6.5), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 6.5), hand_model_available=True, dt_s=0.05, now_s=6.5)
        _, sim_rec2 = ctrl.step(frame=_frame(6.9), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 6.9), hand_model_available=True, dt_s=0.05, now_s=6.9)
        self.assertEqual(sim_rec2.active_command, WheelchairCommand.STOP)
        self.assertFalse(sim_rec2.simulated_armed)
        self.assertFalse(ctrl.arm_mobility(now_s=6.95))
        self.assertTrue(ctrl.state_machine.clear_fault(now_s=6.96))

        # Fault 15 & 16: Re-arm, trigger E-STOP during active motion, reset stays DISARMED, shutdown clean
        self.assertTrue(ctrl.arm_mobility(now_s=7.0))
        ctrl.step(frame=_frame(7.1), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 7.1), hand_model_available=True, dt_s=0.05, now_s=7.1)
        ctrl.step(frame=_frame(7.4), hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.95, 7.4), hand_model_available=True, dt_s=0.05, now_s=7.4)
        dec_es, sim_es = ctrl.step(frame=_frame(7.5), hand_prediction=HandPrediction(HandGestureLabel.CLOSED_FIST, 0.95, 7.5), hand_model_available=True, dt_s=0.05, now_s=7.5)
        self.assertEqual(dec_es.state, SystemState.EMERGENCY_STOP)
        self.assertEqual(sim_es.active_command, WheelchairCommand.STOP)
        ctrl.reset_emergency_stop(now_s=7.6)
        self.assertEqual(ctrl.state_machine.state, SystemState.DISARMED)

        # Fault 9 check again & Fault 16 clean shutdown
        ctrl.switch_mode(AppMode.DIAGNOSTICS, now_s=7.7)
        ctrl.shutdown(now_s=7.8)
        self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)
        self.assertTrue(ctrl.driver.closed)

    def test_faults_dashboard_sqlite_restart_disconnect_and_stale_ack(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "iot_history.db"
            s1 = LocalIoTStateStore(heartbeat_timeout_s=0.5, duplicate_window_s=10.0, db_path=db_path)
            srv1 = CaregiverDashboardServer(host="127.0.0.1", port=0, store=s1)
            srv1.start(background=True)
            try:
                c_code, c_body = _post_json(f"{srv1.url}/api/requests", {"request_type": "Water", "request_id": "req_sql_1"})
                self.assertEqual(c_code, 201)
                # Fault 12: duplicate active Water prevented
                d_code, _ = _post_json(f"{srv1.url}/api/requests", {"request_type": "Water"})
                self.assertEqual(d_code, 409)
            finally:
                srv1.stop()

            # Fault 14: restart server pointing at same SQLite file
            s2 = LocalIoTStateStore(heartbeat_timeout_s=0.5, duplicate_window_s=10.0, db_path=db_path)
            srv2 = CaregiverDashboardServer(host="127.0.0.1", port=0, store=s2)
            srv2.start(background=True)
            try:
                snap = s2.snapshot()
                self.assertTrue(snap["sqlite_persistence"])
                self.assertEqual(len(snap["requests"]), 1)
                self.assertEqual(snap["requests"][0]["request_id"], "req_sql_1")

                a1, _ = _post_json(f"{srv2.url}/api/requests/req_sql_1/ack", {"acknowledged_by": "nurse"})
                self.assertEqual(a1, 200)
                # Stale second acknowledgement prevented cleanly (409)
                a2, b2 = _post_json(f"{srv2.url}/api/requests/req_sql_1/ack", {"acknowledged_by": "nurse"})
                self.assertEqual(a2, 409)
                self.assertEqual(b2["error"], "already_acknowledged")
            finally:
                srv2.stop()

            # Fault 13: patient UI gracefully handles unreachable dashboard
            ui = PatientCommunicationController(dashboard_url="http://127.0.0.1:1", enable_tts=False)
            ui.trigger_button("Water")
            ui.trigger_button("Water")
            self.assertEqual(ui.connection_status, "DISCONNECTED")

    def test_unified_ui_rendering_competition_demo_and_gazenet_import_utility(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        ui = PatientCommunicationController(dwell_seconds=1.5, iot_store=store)
        ctrl = CentralApplicationController(patient_ui=ui)

        demo = run_competition_demo_sequence(ctrl, store=store)
        self.assertTrue(demo["all_stages_passed"], msg=json.dumps(demo, indent=2))
        self.assertEqual(demo["physical_motor_command_enforced"], "STOP")

        # Verify 3-section UI rendering (7-inch 1024x600 and desktop 1200x900)
        health = StartupHealthReport(
            camera_available=False,
            hand_model_available=True,
            gaze_model_available=False,
            gaze_backend="geometric",
            gaze_fallback_active=True,
            calibration_quality="NARROW",
            calibration_advice="Recalibrate",
            dashboard_status="DISABLED",
            safety_state="DISARMED",
            app_mode="COMMUNICATION",
            communication_only=False,
        )
        self.assertEqual(hit_test_nav_tab(0.50, 0.03), AppMode.MOBILITY_SIM)
        for mode in (AppMode.COMMUNICATION, AppMode.MOBILITY_SIM, AppMode.DIAGNOSTICS):
            ctrl.switch_mode(mode)
            img = render_unified_argus_frame(ctrl, health, width=1024, height=600)
            self.assertEqual(img.shape, (600, 1024, 3))

        # Task 11: GazeNet import validation & overwrite guard
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pt_src = tmp / "argus_gazenet_best.pt"
            save_gazenet_checkpoint(pt_src, model=ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")), epoch=3)
            exp_zip = tmp / "ARGUS_GazeNet_Trained_Export.zip"
            with zipfile.ZipFile(exp_zip, "w") as zf:
                zf.write(pt_src, arcname="argus_gazenet_best.pt")

            dest = tmp / "imported_gazenet"
            manifest = import_colab_gazenet_bundle(exp_zip, dest_dir=dest, overwrite=False)
            self.assertTrue(manifest["pytorch_validation"]["valid"])
            self.assertEqual(manifest["pytorch_validation"]["input_spec"]["left_eye"], [1, 3, 64, 96])
            with self.assertRaises(FileExistsError):
                import_colab_gazenet_bundle(exp_zip, dest_dir=dest, overwrite=False)

    def test_run_argus_headless_demo_cli_smoke(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_argus.py",
                "--no-camera",
                "--headless",
                "--demo",
                "--no-dashboard",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("Startup Health Check", proc.stdout)
        self.assertIn('"all_stages_passed": true', proc.stdout)


if __name__ == "__main__":
    unittest.main()
