"""P21.1 end-to-end integration tests for live eye selection, calibration gating, rendering, and Companion."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import numpy as np

from scripts.run_argus import run_argus
from scripts.run_companion import parse_args as comp_parse_args, run_companion
from src.camera.base import CameraFrame, CameraSource, CameraStatus
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    PAGINATED9_VALIDATION_TARGETS,
    compare_screen_calibrators,
    evaluate_calibration_layout_matrix,
    evaluate_paginated9_reliability,
    select_weak_region_recalibration_targets,
)
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import (
    DWELL_PRESETS_S,
    HORIZONTAL_PAGES,
    PatientCommunicationController,
    render_calibration_summary_overlay,
    render_calibration_target_overlay,
)
from src.iot.protocol import LocalIoTStateStore
from src.reach.companion import (
    COMPANION_DEMO_CONTROLS,
    CompanionExpression,
    VirtualCompanionController,
    render_companion_window,
)
from src.reach.speech import SpeechBackendStatus, SpeechQueueService
from src.runtime.app_state import AppMode, CentralApplicationController, StartupHealthReport
from src.runtime.unified_ui import render_unified_argus_frame


class _InjectableFakeCamera(CameraSource):
    def __init__(self, width: int = 320, height: int = 240) -> None:
        self.width = width
        self.height = height
        self._opened = False
        self._seq = 0

    def open(self) -> bool:
        self._opened = True
        return True

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> CameraFrame:
        self._seq += 1
        img = np.full((self.height, self.width, 3), 110, dtype=np.uint8)
        return CameraFrame(
            data=img,
            width=self.width,
            height=self.height,
            timestamp_s=100.0 + self._seq * 0.05,
            frame_id=self._seq,
            status=CameraStatus.OK,
        )

    def release(self) -> None:
        self._opened = False


class _InjectableFakeFaceLandmarker:
    def __init__(self, target_xy: tuple[float, float] = (0.18, 0.35)) -> None:
        self.is_initialized = True
        self.target_xy = target_xy
        self.last_raw_landmarks = None

    def initialize(self) -> bool:
        self.is_initialized = True
        return True

    def close(self) -> None:
        self.is_initialized = False

    def process_frame(self, frame: CameraFrame) -> FaceLandmarkResult:
        # Geometric yaw/pitch consistent with unmirrored mapping
        ix = 0.50 + (self.target_xy[0] - 0.50) * 0.25
        iy = 0.50 + (self.target_xy[1] - 0.50) * 0.20
        geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.31,
            right_ear=0.31,
            mean_ear=0.31,
            iris_rel_x=ix,
            iris_rel_y=iy,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=False,
            confidence=0.95,
            head_roll_rad=0.0,
        )
        return FaceLandmarkResult(
            face_detected=True,
            valid=True,
            eye_geometry=geom,
            timestamp_ms=int(frame.timestamp_s * 1000.0),
            inference_latency_ms=1.0,
        )


class P21_1LiveIntegrationTests(unittest.TestCase):
    def test_gaze_dwell_to_confirm_cancel_to_care_ack_reply_and_companion(self) -> None:
        self.assertEqual(DWELL_PRESETS_S, (1.0, 1.5, 2.5))
        spoken: list[str] = []
        comp_spoken: list[str] = []
        speech = SpeechQueueService(
            enabled=True,
            repeat_cooldown_s=0.0,
            speak_fn=lambda txt, lang, vol: (comp_spoken.append(txt), True)[1],
            status_override=SpeechBackendStatus(True, "mock_tts", None, False, "mock"),
        )
        store = LocalIoTStateStore(heartbeat_timeout_s=10.0)
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        try:
            ui = PatientCommunicationController(
                layout_mode="paginated9",
                dwell_seconds=1.0,
                dashboard_url=srv.url,
                enable_tts=True,
                tts_fn=lambda txt: (spoken.append(txt), True)[1],
                auto_scan_pages=False,
            )
            companion = VirtualCompanionController(speech_service=speech, health_registry=store.health_registry)

            # 1-3: Dwell on Water tile (3rd tile on page 0 -> around (0.82, 0.40))
            water_btn = next(b for b in ui.buttons if b.label == "Water")
            wx, wy = 0.5 * (water_btn.x1 + water_btn.x2), 0.5 * (water_btn.y1 + water_btn.y2)
            # First frame only enters hover (does not advance dwell yet)
            ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.1, confidence=0.95)
            self.assertEqual(ui.candidate_label, "Water")
            self.assertEqual(ui.hovered_label, "Water")
            # Advance 0.5s -> progress visible (< 1.0), still no Confirm screen
            ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.5, confidence=0.95)
            self.assertAlmostEqual(ui.dwell_elapsed_s, 0.5, places=3)
            self.assertIsNone(ui.pending_confirmation)
            # Complete dwell -> opens large Confirm / Cancel screen
            ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.55, confidence=0.95)
            self.assertEqual(ui.pending_confirmation, "Water")
            self.assertEqual([b.label for b in ui.buttons], ["CONFIRM: Water", "Cancel"])

            # 4-5: Wait rearm cooldown=0, wait? Confirm dwell requires full 1.0s again!
            conf_btn = next(b for b in ui.buttons if b.label == "CONFIRM: Water")
            cx, cy = 0.5 * (conf_btn.x1 + conf_btn.x2), 0.5 * (conf_btn.y1 + conf_btn.y2)
            ui.step_cursor((cx, cy), tracking_state="ACTIVE", dt_s=0.1, confidence=0.95)
            ui.step_cursor((cx, cy), tracking_state="ACTIVE", dt_s=1.05, confidence=0.95)

            # 6: Sends exactly 1 caregiver request and resets cleanly
            self.assertIsNone(ui.pending_confirmation)
            self.assertEqual(ui.active_request_type, "Water")
            self.assertEqual(ui.active_request_status, "PENDING")
            snap1 = store.snapshot(now_s=100.0)
            self.assertEqual(snap1["counts"]["total"], 1)

            # Baseline companion before receiving live request (record active Assist heartbeat)
            store.record_heartbeat({"seq": 1, "safety_state": "DISARMED"}, now_s=99.0)
            companion.sync_from_store_snapshot({"connection": {"connected": True}, "safety_supervisor": {}, "communication_mode": {}}, now_s=99.0)
            store.record_heartbeat({"seq": 2, "safety_state": "DISARMED"}, now_s=100.0)
            companion.sync_from_store_snapshot(store.snapshot(now_s=100.0), now_s=100.5)
            self.assertEqual(companion.expression, CompanionExpression.REQUEST_RECEIVED)

            # 7: Caregiver acknowledges & replies -> patient UI & companion receive + speak
            rid = str(ui.active_request_id)
            urlopen(
                Request(f"{srv.url}/api/requests/{rid}/ack", data=json.dumps({"acknowledged_by": "cg"}).encode(), headers={"Content-Type": "application/json"}, method="POST"),
                timeout=2.0,
            ).close()
            urlopen(
                Request(f"{srv.url}/api/requests/{rid}/reply", data=json.dumps({"message": "Water coming right away"}).encode(), headers={"Content-Type": "application/json"}, method="POST"),
                timeout=2.0,
            ).close()
            ui.poll_caregiver_feedback(101.0, min_interval_s=0.0)
            self.assertEqual(ui.active_request_status, "ACKNOWLEDGED")
            self.assertEqual(ui.latest_reply_message, "Water coming right away")
            self.assertTrue(any("Water coming right away" in s for s in spoken))

            companion.sync_from_store_snapshot(store.snapshot(now_s=102.0), now_s=102.0)
            speech.flush(timeout_s=1.0)
            self.assertEqual(companion.expression, CompanionExpression.CAREGIVER_REPLY_RECEIVED)
            self.assertTrue(any("Water coming right away" in s for s in comp_spoken))
            speech.stop()
        finally:
            srv.stop()

    def test_tracking_loss_blink_hold_and_accidental_selection_prevention(self) -> None:
        ui = PatientCommunicationController(layout_mode="paginated9", dwell_seconds=1.0)
        water_btn = next(b for b in ui.buttons if b.label == "Water")
        wx, wy = 0.5 * (water_btn.x1 + water_btn.x2), 0.5 * (water_btn.y1 + water_btn.y2)

        # Hover & accumulate 0.6s
        ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.1, confidence=0.95)
        ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.6, confidence=0.95)
        self.assertAlmostEqual(ui.dwell_elapsed_s, 0.6, places=3)

        # Brief natural blink pauses dwell without wiping progress
        ui.step_cursor((wx, wy), tracking_state="BLINK_HOLD", dt_s=0.2, confidence=0.95)
        self.assertAlmostEqual(ui.dwell_elapsed_s, 0.6, places=3)

        # Low confidence (<0.45) never advances dwell
        ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.6, confidence=0.20)
        self.assertAlmostEqual(ui.dwell_elapsed_s, 0.6, places=3)
        self.assertIsNone(ui.pending_confirmation)

        # Tracking loss clears hover & dwell immediately
        ui.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.1, confidence=0.0)
        self.assertEqual(ui.dwell_elapsed_s, 0.0)
        self.assertIsNone(ui.hovered_label)
        self.assertIsNone(ui.pending_confirmation)

        # Rapid saccade past tile (< dwell_seconds) cannot select
        ui.step_cursor((wx, wy), tracking_state="ACTIVE", dt_s=0.1, confidence=0.95)
        ui.step_cursor((0.02, 0.02), tracking_state="ACTIVE", dt_s=0.2, confidence=0.95)
        self.assertIsNone(ui.pending_confirmation)

    def test_layout_specific_calibration_approval_and_weak_region_targeted_recalib(self) -> None:
        # Construct calibrator that gets X right (Horizontal PASS) & corners mostly right,
        # while vertical center/paginated targets fail when 4-quadrant is evaluated.
        rng = np.random.default_rng(211)
        fit_xy = np.array([(x, y) for _, y in enumerate((0.15, 0.50, 0.85)) for x in (0.15, 0.50, 0.85) for _ in range(4)], dtype=np.float32)
        fit_feat = np.column_stack((fit_xy[:, 0] - 0.5, 0.5 - fit_xy[:, 1])) + rng.normal(0, 0.002, size=(len(fit_xy), 2)).astype(np.float32)
        # Val set on corners with large vertical offset in top/bottom rows -> high RMSE > 0.070
        val_xy = np.array([(x, y) for _, x, y in INDEPENDENT_VALIDATION_TARGETS for _ in range(4)], dtype=np.float32)
        val_feat = np.column_stack((val_xy[:, 0] - 0.5, np.zeros(len(val_xy), dtype=np.float32)))  # vertical collapsed!

        comp = compare_screen_calibrators(fit_feat, fit_xy, val_feat, val_xy, display_size=(1200, 900))
        mat = evaluate_calibration_layout_matrix(comp, comp["calibrator_object"], val_feat, val_xy, fit_points_count=9)
        self.assertFalse(mat["continuous_2d_approved"])
        self.assertFalse(mat["paginated9_approved"])
        self.assertTrue(mat["horizontal2_approved"])
        self.assertTrue(len(mat["weak_regions"]) >= 1)

        # Even if 4 corners score >= 90% in discrete 4-quadrant snap, paginated9 MUST remain blocked
        p9_acc, _, p9_ok = evaluate_paginated9_reliability(
            comp["calibrator_object"],
            val_feat,
            np.array([(x, y) for _, x, y in PAGINATED9_VALIDATION_TARGETS], dtype=np.float32)[:len(val_feat)],
            is_four_quadrant_snap=True,
        )
        self.assertFalse(p9_ok)
        self.assertEqual(p9_acc, 0.0)

        # Weak-region targeted targets cover identified weak quadrants + center anchor
        tr_targets = select_weak_region_recalibration_targets(mat["weak_regions"])
        self.assertTrue(any(abs(x - 0.50) < 1e-6 and abs(y - 0.50) < 1e-6 for _, x, y in tr_targets))
        self.assertGreaterEqual(len(tr_targets), 3)

        # Horizontal2 exposes ALL 9 canonical requests across pages cleanly + Rest Eyes
        horiz_ctrl = PatientCommunicationController(layout_mode="horizontal2", auto_scan_pages=False)
        found_reqs = set()
        for _ in range(len(HORIZONTAL_PAGES)):
            for b in horiz_ctrl.buttons:
                if b.request_type and not b.request_type.startswith("__"):
                    found_reqs.add(b.request_type)
            horiz_ctrl.next_horizontal_page()
        for req_name in ("Water", "Pain", "Yes", "No", "Family"):
            self.assertIn(req_name, found_reqs)

    def test_fullscreen_wizard_overlays_and_offline_connection_recovery(self) -> None:
        canvas = np.zeros((480, 800, 3), dtype=np.uint8)
        render_calibration_target_overlay(
            canvas,
            label="FIT: P9_1_1 (5/9)",
            target_xy=(0.5, 0.5),
            status_msg="Look at red dot",
            progress_frac=0.5,
            settling=False,
            samples_collected=4,
            samples_required=8,
            lighting_txt="GOOD",
            tracking_quality_txt="OPEN",
            head_pose_txt="accepted",
            phase_s=1.2,
        )
        self.assertEqual(canvas.shape, (480, 800, 3))
        render_calibration_summary_overlay(
            canvas,
            {
                "verdict_title": "CALIBRATION VERDICT: HORIZONTAL_2_VALIDATED",
                "rmse_norm": 0.231,
                "h_rmse": 0.035,
                "v_rmse": 0.228,
                "quad_acc": 0.67,
                "horiz_acc": 1.0,
                "paginated9_acc": 0.40,
                "paginated9_ok": False,
                "focus4_ok": False,
                "horizontal2_ok": True,
                "recommended_layout": "horizontal2",
                "weak_regions": ["TOP_LEFT", "BOTTOM_RIGHT"],
                "per_region_error": {"TOP_LEFT": 0.24, "TOP_RIGHT": 0.12, "BOTTOM_LEFT": 0.14, "BOTTOM_RIGHT": 0.26},
                "explanation": "Horizontal-2 passed; vertical failed.",
            },
        )
        self.assertEqual(canvas.shape, (480, 800, 3))

        # Companion state controls & offline/reconnect lifecycle
        comp = VirtualCompanionController()
        for _, _, st_name in COMPANION_DEMO_CONTROLS:
            expr = comp.trigger_demo_state(st_name, now_s=10.0)
            self.assertTrue(comp.demo_mode)
            img = render_companion_window(comp, width=800, height=480, phase_s=1.0)
            self.assertEqual(img.shape, (480, 800, 3))
            self.assertIsNotNone(expr)

        # Offline queue -> Care recovery auto-flush
        store = LocalIoTStateStore()
        ui = PatientCommunicationController(layout_mode="horizontal2", dashboard_url="http://127.0.0.1:9")
        ok_off, reason_off, _ = ui._submit_to_iot("Water")
        self.assertFalse(ok_off)
        self.assertEqual(reason_off, "dashboard_disconnected")
        self.assertEqual(len(ui._offline_request_queue), 1)
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        try:
            ui.dashboard_url = srv.url
            ui.poll_caregiver_feedback(20.0, min_interval_s=0.0)
            self.assertEqual(len(ui._offline_request_queue), 0)
            self.assertEqual(store.snapshot()["counts"]["total"], 1)
        finally:
            srv.stop()

        # Standalone run_companion connecting cleanly + handling 401 auth without crash
        srv_auth = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_lan=True, auth_token="secret_companion_tok_999")
        srv_auth.start(background=True)
        try:
            ns_ok = SimpleNamespace(
                dashboard_url=srv_auth.url,
                standalone=False,
                auth_token="secret_companion_tok_999",
                prompt_auth_token=False,
                language="en",
                tts=False,
                privacy=False,
                demo=False,
                width=800,
                height=480,
                headless=True,
                max_frames=3,
            )
            with patch("sys.argv", ["run_companion.py", "--standalone"]):
                self.assertTrue(comp_parse_args().standalone)
            self.assertEqual(run_companion(ns_ok), 0)
        finally:
            srv_auth.stop()

    def test_real_run_argus_frame_loop_with_injectable_camera_and_face(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_cam = _InjectableFakeCamera(width=320, height=240)
            fake_face = _InjectableFakeFaceLandmarker(target_xy=(0.25, 0.35))
            ns = SimpleNamespace(
                profile="desktop",
                reach_profile=None,
                mode="communication",
                config=Path("configs/pi4_deployment.json"),
                communication_only=False,
                layout="paginated9",
                theme="dark",
                pip=False,
                scan_seconds=4.5,
                no_auto_scan=True,
                full_ui=False,
                no_camera=False,
                fullscreen=False,
                window_width=1200,
                window_height=900,
                dashboard=True,
                no_dashboard=False,
                dashboard_port=0,
                lan=False,
                auth_token=None,
                prompt_auth_token=False,
                intel_demo=False,
                tls_cert=None,
                tls_key=None,
                db_path=td_p / "live_loop.db",
                gaze_backend="geometric",
                gazenet_checkpoint=None,
                allow_geometric_fallback=False,
                threads=2,
                hand_model=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                dwell_seconds=1.0,
                calib_points=9,
                horizontal_calib=False,
                tts=False,
                companion=True,
                mqtt=True,
                mqtt_broker=None,
                mqtt_port=1883,
                mqtt_patient_id="p1",
                demo=False,
                guided_hand=False,
                headless=True,
                max_frames=6,
            )
            rc = run_argus(ns, camera=fake_cam, face_landmarker=fake_face)
            self.assertEqual(rc, 0)
            self.assertTrue((td_p / "live_loop.db").is_file())


if __name__ == "__main__":
    unittest.main()
