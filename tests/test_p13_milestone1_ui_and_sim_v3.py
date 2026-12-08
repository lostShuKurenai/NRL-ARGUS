"""P13 Milestone 1 tests: P13-A Fullscreen Patient UI (FOCUS_4/HORIZONTAL_2/DIAGNOSTIC) & P13-B Mobility Sim V3."""

from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.run_argus import run_argus
from scripts.run_simulator import render_simulator_canvas, run_simulator
from src.camera import DisplayViewportTransform, OpenCVCamera
from src.control.commands import WheelchairCommand
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot.patient_ui import (
    HORIZONTAL_PAGES,
    PatientCommunicationController,
    SUPPORTED_UI_LAYOUTS,
    render_patient_communication_screen,
)
from src.iot.protocol import LocalIoTStateStore
from src.runtime.app_state import AppMode, CentralApplicationController, StartupHealthReport
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH
from src.runtime.unified_ui import render_unified_argus_frame
from src.sim import DifferentialDriveSimulator, SimulatorConfig
from tests.test_p11_platform_suite import _ScriptedFakeCapture, _StubFaceLandmarker, _StubHandLandmarker


class TestP13AccessibleLayoutsAndTransform(unittest.TestCase):
    """Verify P13-A FOCUS_4, HORIZONTAL_2, DIAGNOSTIC, legacy, shared transform & calibration gating."""

    def test_focus4_area_bilingual_confirm_cancel_and_calib_gate(self) -> None:
        store = LocalIoTStateStore()
        ctrl = PatientCommunicationController(layout_mode="focus4", iot_store=store, dwell_seconds=1.0)
        self.assertEqual([b.label for b in ctrl.buttons], ["Water", "Food", "Washroom", "Help"])

        # Usable body region [0.045..0.955] x [0.012..0.988]
        usable_area = (0.988 - 0.012) * (0.955 - 0.045)
        tile_area = sum((b.x2 - b.x1) * (b.y2 - b.y1) for b in ctrl.buttons)
        self.assertGreaterEqual(tile_area / usable_area, 0.90)

        # Equal tile sizes
        ws = [round(b.x2 - b.x1, 4) for b in ctrl.buttons]
        hs = [round(b.y2 - b.y1, 4) for b in ctrl.buttons]
        self.assertEqual(len(set(ws)), 1)
        self.assertEqual(len(set(hs)), 1)

        # Gate NEVER bypassed when uncalibrated even with large tiles
        ctrl.set_gaze_selection_allowed(False, "uncalibrated")
        ctrl.step_cursor((0.20, 0.25), tracking_state="ACTIVE", dt_s=2.0, is_diagnostic_mouse=False)
        self.assertIsNone(ctrl.pending_confirmation)

        # Unlock and select "Food" -> modal Confirm / Cancel -> Confirm -> maps to "Meal" in IoT store
        ctrl.set_gaze_selection_allowed(True)
        ctrl.step_cursor((0.75, 0.25), tracking_state="ACTIVE", dt_s=0.1)
        ctrl.step_cursor((0.75, 0.25), tracking_state="ACTIVE", dt_s=1.1)
        self.assertEqual(ctrl.pending_confirmation, "Food")
        self.assertEqual(len(ctrl.buttons), 2)
        ctrl.step_cursor((0.25, 0.50), tracking_state="ACTIVE", dt_s=0.1)
        ctrl.step_cursor((0.25, 0.50), tracking_state="ACTIVE", dt_s=1.1)
        self.assertIsNone(ctrl.pending_confirmation)
        self.assertEqual(ctrl.active_request_type, "Meal")

        img = render_patient_communication_screen(ctrl, width=1024, height=600, cursor_xy=(0.25, 0.25))
        self.assertEqual(img.shape, (600, 1024, 3))

    def test_horizontal2_pages_autoscan_and_zero_vertical_requirement(self) -> None:
        ctrl = PatientCommunicationController(
            layout_mode="horizontal2",
            auto_scan_pages=True,
            horizontal_scan_interval_s=2.0,
            dwell_seconds=0.8,
        )
        self.assertEqual(len(ctrl.buttons), 2)
        for b in ctrl.buttons:
            # Tall capture band covers center band without requiring vertical sweep
            self.assertTrue(b.contains((b.x1 + b.x2) * 0.5, 0.20))
            self.assertTrue(b.contains((b.x1 + b.x2) * 0.5, 0.50))
            self.assertTrue(b.contains((b.x1 + b.x2) * 0.5, 0.80))

        # Auto-scan advances page when idle outside tile band (e.g. top edge y=0.02)
        ctrl.step_cursor((0.50, 0.02), tracking_state="ACTIVE", dt_s=2.1)
        self.assertEqual(ctrl.horizontal_page_index, 1)
        self.assertEqual([b.label for b in ctrl.buttons], [HORIZONTAL_PAGES[1][0][0], HORIZONTAL_PAGES[1][1][0]])

        # Pausing / hovering freezes scan & toggles cleanly
        self.assertFalse(ctrl.toggle_auto_scan())
        ctrl.step_cursor((0.50, 0.02), tracking_state="ACTIVE", dt_s=5.0)
        self.assertEqual(ctrl.horizontal_page_index, 1)

        # Layout cycling covers all 4 modes
        seen = [ctrl.layout_mode]
        for _ in range(3):
            seen.append(ctrl.cycle_layout_mode())
        self.assertEqual(set(seen), set(SUPPORTED_UI_LAYOUTS))

    def test_shared_viewport_transform_and_layout_preview_isolation(self) -> None:
        # 1200x900 canvas inside 1920x1080 fullscreen pillarboxed window
        xf = DisplayViewportTransform(canvas_width=1200, canvas_height=900, window_width=1920, window_height=1080)
        self.assertEqual((xf.viewport_width, xf.viewport_height), (1440, 1080))
        self.assertEqual(xf.viewport_x, 240)
        nx, ny = xf.window_px_to_norm(240 + 720, 540)
        self.assertAlmostEqual(nx, 0.5, places=3)
        self.assertAlmostEqual(ny, 0.5, places=3)

        app = CentralApplicationController(
            patient_ui=PatientCommunicationController(layout_mode="focus4")
        )
        health = StartupHealthReport(
            camera_available=True,
            hand_model_available=True,
            gaze_model_available=True,
            gaze_backend="gazenet_ds_cnn_onnx",
            gaze_fallback_active=False,
            calibration_quality="GOOD",
            calibration_advice="ok",
            dashboard_status="DISABLED",
            safety_state="DISARMED",
            app_mode="COMMUNICATION",
            communication_only=False,
        )
        white_cam = np.full((240, 320, 3), 255, dtype=np.uint8)
        f4 = render_unified_argus_frame(app, health, width=1024, height=600, camera_preview=white_cam)
        self.assertEqual(f4.shape, (600, 1024, 3))
        # Bottom-right corner where PIP would appear in legacy/diagnostic stays dark in focus4
        self.assertLess(float(np.mean(f4[600 - 120 : 600 - 60, 1024 - 160 : 1024 - 40])), 80.0)

        app.patient_ui.set_layout_mode("diagnostic")
        diag = render_unified_argus_frame(app, health, width=1024, height=600, camera_preview=white_cam)
        self.assertGreater(float(np.mean(diag[600 - 120 : 600 - 60, 1024 - 160 : 1024 - 40])), 180.0)


class TestP13BMobilitySimulatorV3(unittest.TestCase):
    """Verify P13-B top-down animated wheelchair, distance, stops, skeleton PIP, and loop integration."""

    def test_simulator_distance_wheel_rotation_and_stop_invariants(self) -> None:
        sim = DifferentialDriveSimulator(SimulatorConfig())
        s0 = sim.step(WheelchairCommand.FORWARD, 0.25, simulated_armed=False, emergency_stop=False)
        self.assertEqual(s0.active_command, WheelchairCommand.STOP)
        self.assertEqual(s0.distance_traveled_m, 0.0)

        # Armed movement accumulates distance & rotates wheels
        for _ in range(5):
            s1 = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=False, mode="AI_HAND_ONLY")
        self.assertEqual(s1.active_command, WheelchairCommand.FORWARD)
        self.assertGreater(s1.distance_traveled_m, 0.1)
        self.assertGreater(s1.left_wheel_angle_rad, 0.0)

        # Disarm / E-STOP halts cleanly without drift
        s2 = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=True, mode="AI_HAND_ONLY")
        self.assertEqual(s2.active_command, WheelchairCommand.STOP)
        self.assertEqual(s2.linear_speed_mps, 0.0)

        canvas = render_simulator_canvas(
            sim,
            width=1200,
            height=900,
            proposed_intent=WheelchairCommand.FORWARD,
            state_label="EMERGENCY_STOP",
            gesture_txt="closed_fist",
            gaze_txt="ISOLATED",
            reason_txt="estop_latched",
            hand_raw_label="closed_fist",
            hand_confidence=0.96,
        )
        self.assertEqual(canvas.shape, (900, 1200, 3))

        sim.reset_pose()
        self.assertEqual(sim.snapshot().distance_traveled_m, 0.0)

    def test_run_argus_focus4_and_simulator_ai_loops(self) -> None:
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        make_cam = lambda: OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 6))

        rc_sim = run_simulator(
            Namespace(
                mode="ai",
                no_camera=False,
                checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                hand_model=Path("models/hand/hand_landmarker.task"),
                camera_index=0,
                fourcc="MJPG",
                buffer_size=1,
                preset="slalom",
                headless=True,
                max_frames=3,
            ),
            camera=make_cam(),
            hand_landmarker=_StubHandLandmarker(),
        )
        self.assertEqual(rc_sim, 0)

        with tempfile.TemporaryDirectory() as tmp:
            rc_argus = run_argus(
                Namespace(
                    profile="desktop",
                    mode="communication",
                    layout="focus4",
                    scan_seconds=3.0,
                    no_auto_scan=False,
                    config=DEFAULT_PI_CONFIG_PATH,
                    communication_only=False,
                    full_ui=False,
                    no_camera=False,
                    fullscreen=False,
                    window_width=1200,
                    window_height=900,
                    dashboard=False,
                    no_dashboard=True,
                    dashboard_port=8765,
                    lan=False,
                    auth_token=None,
                    tls_cert=None,
                    tls_key=None,
                    db_path=Path(tmp) / "care.db",
                    gaze_backend="gazenet_ds_cnn_onnx",
                    gazenet_checkpoint=None,
                    allow_geometric_fallback=False,
                    threads=2,
                    hand_model=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                    dwell_seconds=1.5,
                    calib_points=9,
                    tts=False,
                    demo=False,
                    guided_hand=False,
                    headless=True,
                    max_frames=3,
                ),
                camera=make_cam(),
                hand_landmarker=_StubHandLandmarker(),
                face_landmarker=_StubFaceLandmarker(),
            )
            self.assertEqual(rc_argus, 0)


if __name__ == "__main__":
    unittest.main()
