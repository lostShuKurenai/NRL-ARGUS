"""P7 regression tests: vertical iris stability, 4-tile UI, ARGUS Care LAN auth, and live preview."""

import http.cookiejar
import json
from pathlib import Path
import subprocess
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener, urlopen

import numpy as np

from src.eye.features import extract_eye_geometry
from src.iot import (
    CaregiverDashboardServer,
    LocalIoTStateStore,
    PatientCommunicationController,
    discover_local_lan_ip,
    format_smartphone_pairing_info,
)
from src.runtime import AppMode, CentralApplicationController, StartupHealthReport
from src.runtime.unified_ui import annotate_live_webcam_preview, render_unified_argus_frame
from tests.test_eye_and_gaze import _mock_face_landmarks


class TestP7LiveUIAndArgusCare(unittest.TestCase):
    """Covers Tasks 1-7 software invariants without live webcam."""

    def test_vertical_iris_ratio_stable_under_eyelid_droop(self) -> None:
        g_wide = extract_eye_geometry(_mock_face_landmarks(ear_height=0.025, iris_y_offset=0.0), image_width=640, image_height=480)
        g_droop = extract_eye_geometry(_mock_face_landmarks(ear_height=0.008, iris_y_offset=0.0), image_width=640, image_height=480)
        self.assertTrue(g_wide.valid and g_droop.valid)
        self.assertAlmostEqual(g_wide.iris_rel_y, 0.50, places=3)
        self.assertAlmostEqual(g_droop.iris_rel_y, 0.50, places=3)

        g_up = extract_eye_geometry(_mock_face_landmarks(ear_height=0.018, iris_y_offset=-0.012), image_width=640, image_height=480)
        g_dn = extract_eye_geometry(_mock_face_landmarks(ear_height=0.018, iris_y_offset=0.012), image_width=640, image_height=480)
        self.assertLess(g_up.iris_rel_y, 0.40)
        self.assertGreater(g_dn.iris_rel_y, 0.60)

    def test_simple_4_tile_patient_ui_help_mapping_and_gaze_block_guard(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        ui = PatientCommunicationController(dwell_seconds=1.5, iot_store=store, simple_mode=True)
        self.assertEqual([b.label for b in ui.buttons], ["Water", "Meal", "Washroom", "Help"])

        # Blocked gaze must NOT trigger dwell; diagnostic mouse bypasses block cleanly
        help_btn = ui.buttons[3]
        hxy = (0.5 * (help_btn.x1 + help_btn.x2), 0.5 * (help_btn.y1 + help_btn.y2))
        ui.set_gaze_selection_allowed(False, "Calibration rejected")
        ui.step_cursor(hxy, tracking_state="ACTIVE", dt_s=2.0, is_diagnostic_mouse=False)
        self.assertIsNone(ui.pending_confirmation)

        # Mouse / trigger works and maps Help -> Assistance
        ui.trigger_button("Help")
        ui.trigger_button("Help")
        self.assertEqual(ui.active_request_type, "Assistance")
        self.assertEqual(store.snapshot()["requests"][0]["request_type"], "Assistance")

    def test_argus_care_mobile_pwa_and_lan_unauthorized_rejection(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        srv = CaregiverDashboardServer(
            host="127.0.0.1",
            port=0,
            store=store,
            enable_lan=True,
            auth_token="secret_care_tok_123",
        )
        srv.start(background=True)
        try:
            # 1. Unauthenticated /api/state & /api/requests rejected with HTTP 401
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{srv.url}/api/state", timeout=2.0)
            self.assertEqual(ctx.exception.code, 401)

            req_unauth = Request(
                f"{srv.url}/api/requests",
                data=json.dumps({"request_type": "Water"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx2:
                urlopen(req_unauth, timeout=2.0)
            self.assertEqual(ctx2.exception.code, 401)

            # 2. Motor API blocked 403 even on LAN
            req_motor = Request(
                f"{srv.url}/api/motor",
                data=b"{}",
                headers={"Content-Type": "application/json", "Authorization": "Bearer secret_care_tok_123"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx3:
                urlopen(req_motor, timeout=2.0)
            self.assertEqual(ctx3.exception.code, 403)

            # 3. PWA manifest & service worker served cleanly; pairing text hides secret token
            with urlopen(f"{srv.url}/manifest.webmanifest", timeout=2.0) as mf:
                manifest = json.loads(mf.read().decode("utf-8"))
                self.assertEqual(manifest["short_name"], "ARGUS Care")

            pairing = format_smartphone_pairing_info(srv.url, has_tls=False, lan_enabled=True)
            self.assertNotIn("secret_care_tok_123", pairing)
            self.assertTrue(len(discover_local_lan_ip()) >= 7)

            # 4. Authenticated /login sets HMAC cookie -> GET / & /api/state return 200
            cj = http.cookiejar.CookieJar()
            opener = build_opener(HTTPCookieProcessor(cj))
            login_req = Request(
                f"{srv.url}/login",
                data=json.dumps({"token": "secret_care_tok_123"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(login_req, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
            with opener.open(f"{srv.url}/", timeout=2.0) as page:
                html = page.read().decode("utf-8")
                self.assertIn("ARGUS Care", html)
                self.assertIn("पानी", html)
        finally:
            srv.stop()

    def test_live_landmark_preview_and_diagnostic_overlay(self) -> None:
        lms = _mock_face_landmarks(iris_x_offset=0.015)
        geom = extract_eye_geometry(lms, image_width=640, image_height=480)
        hand_pts = np.linspace(0.2, 0.8, 63, dtype=np.float32).reshape(21, 3)
        bgr = np.full((480, 640, 3), 100, dtype=np.uint8)
        prev = annotate_live_webcam_preview(
            bgr, eye_geometry=geom, hand_landmarks=hand_pts, is_genuine_webcam=True
        )
        self.assertEqual(prev.shape, (270, 360, 3))

        ctrl = CentralApplicationController()
        health = StartupHealthReport(
            camera_available=True,
            hand_model_available=True,
            gaze_model_available=True,
            gaze_backend="geometric",
            gaze_fallback_active=False,
            calibration_quality="MODERATE",
            calibration_advice="OK",
            dashboard_status="ACTIVE",
            safety_state="DISARMED",
            app_mode="DIAGNOSTICS",
            communication_only=False,
        )
        ctrl.switch_mode(AppMode.DIAGNOSTICS)
        out = render_unified_argus_frame(
            ctrl,
            health,
            raw_gaze_xy=(0.45, 0.52),
            cursor_xy=(0.46, 0.51),
            hand_label_txt="open_palm",
            hand_conf=0.92,
            hand_top3=(("open_palm", 0.92), ("point_up", 0.05), ("other_hand", 0.03)),
            camera_preview=prev,
        )
        self.assertEqual(out.shape, (900, 1200, 3))

    def test_validate_live_p7_synthetic_mode_runs_and_saves_zero_images(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/validate_live_p7.py", "--mode", "synthetic-check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertFalse(data["webcam_images_saved"])
        self.assertEqual(data["physical_motor_command"], "STOP")
        self.assertEqual(data["simple_4_target_buttons"], ["Water", "Meal", "Washroom", "Help"])


if __name__ == "__main__":
    unittest.main()
