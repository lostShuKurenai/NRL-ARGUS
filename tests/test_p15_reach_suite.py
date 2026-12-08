"""Comprehensive regression checks for P15 ARGUS Assist V3, Care V3, Speech, and Reach foundations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from scripts.intel_demo_checks import walkthrough_reach
from src.camera import CameraFrame, CameraStatus
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import (
    ASSIST_V3_REQUESTS,
    DWELL_PRESETS_S,
    PatientCommunicationController,
    render_patient_communication_screen,
)
from src.iot.protocol import (
    CAREGIVER_REPLY_PRESETS,
    LocalIoTStateStore,
    RequestStatus,
    resolve_canonical_request_type,
)
from src.reach.events import ReachEvent, SafetyEventState
from src.reach.speech import SpeechBackendStatus, SpeechQueueService
from src.reach.supervisor import SafetyEventSupervisor
from src.runtime.app_state import AppMode, CentralApplicationController


def _http_json(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=hdrs, method=method)
    try:
        with urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


class TestReachDemo(unittest.TestCase):
    def test_synthetic_safety_walkthrough(self):
        self.assertEqual(walkthrough_reach()["explicit_local_reset"], "DISARMED")

    def test_acknowledged_lock_survives_history_pressure_and_restart(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "care.db"
            store = LocalIoTStateStore(
                db_path=database, supervisor=SafetyEventSupervisor(max_events=20, dedup_window_s=0),
            )
            accepted, _, urgent = store.inject_simulated_safety_event("POSSIBLE_FALL")
            self.assertTrue(accepted)
            self.assertEqual(store.acknowledge_safety_event(urgent["event_id"])[0], "acknowledged")
            for index in range(105):
                accepted, _, event = store.supervisor.raise_event(
                    "CAMERA_OFFLINE", event_id=f"warning-{index}", source="replay", simulated=True,
                )
                self.assertTrue(accepted)
                self.assertEqual(store.resolve_safety_event(event.event_id)[0], "resolved")
            self.assertTrue(store.supervisor.mobility_locked)
            restored = LocalIoTStateStore(db_path=database)
            self.assertTrue(restored.supervisor.mobility_locked)
            self.assertEqual(restored.resolve_safety_event(urgent["event_id"])[0], "resolved")
            self.assertFalse(restored.supervisor.mobility_locked)

    def test_manual_dwell_and_authenticated_care_ack_without_camera_or_socket(self):
        store = LocalIoTStateStore(heartbeat_timeout_s=1.0)
        patient = PatientCommunicationController(layout_mode="focus4", dwell_seconds=0.8, iot_store=store)
        controller = CentralApplicationController(patient_ui=patient, communication_only=True)
        self.addCleanup(controller.shutdown)
        frame = CameraFrame(data=np.zeros((4, 4, 3), dtype=np.uint8), width=4, height=4,
                            timestamp_s=1.0, frame_id=1, status=CameraStatus.OK)
        for duration in (0.1, 1.0):
            controller.step(frame=frame, cursor_xy=(0.75, 0.25), tracking_state="ACTIVE",
                            gaze_confidence=0.1, dt_s=duration)
        self.assertIsNone(patient.pending_confirmation)
        for xy in ((0.75, 0.25), (0.25, 0.5)):
            for duration in (0.1, 1.0):
                controller.step(frame=None, cursor_xy=xy, tracking_state="ACTIVE",
                                is_diagnostic_mouse=True, dt_s=duration)
        self.assertEqual(patient.active_request_type, "Meal")
        request_id = patient.active_request_id
        token = "test-credential-in-memory"
        server = CaregiverDashboardServer(store=store, enable_lan=True, auth_token=token,
                                          enable_experimental_controls=False)
        handler_class = server._build_handler()

        def post(path, *, authorized):
            handler = handler_class.__new__(handler_class)
            handler.path = path
            handler.headers = {"Authorization": f"Bearer {token}"} if authorized else {}
            handler._read_json = lambda: {}
            responses = []
            handler._send_json = lambda code, payload: responses.append((code, payload))
            handler.do_POST()
            self.assertEqual(len(responses), 1)
            return responses[0]

        self.assertEqual(post(f"/api/requests/{request_id}/ack", authorized=False)[0], 401)
        self.assertEqual(post(f"/api/requests/{request_id}/ack", authorized=True)[0], 200)
        self.assertEqual(store.snapshot()["requests"][0]["status"], "ACKNOWLEDGED")
        self.assertEqual(post("/api/safety/simulate", authorized=True)[0], 404)
        self.assertEqual(post("/api/motor", authorized=True), (
            403, {"error": "motor_control_disabled", "actual_motor_command": "STOP"},
        ))
        store.record_heartbeat({}, now_s=1.0)
        self.assertTrue(store.connection_status(now_s=1.0)["connected"])
        self.assertFalse(store.connection_status(now_s=3.0)["connected"])
        store.record_heartbeat({}, now_s=4.0)
        self.assertTrue(store.connection_status(now_s=4.0)["connected"])

    def test_event_round_trip_preserves_simulated_flag(self):
        event = ReachEvent(event_type="CAMERA_OFFLINE", simulated=True, payload={"state": "offline"})
        self.assertEqual(ReachEvent.from_dict(event.to_dict()).to_dict(), event.to_dict())
        with self.assertRaises(ValueError):
            ReachEvent(payload={"motor_pwm": 1})

    def test_nine_requests_canonical_alias_dedup_serialization_and_urgent_lock(self):
        self.assertEqual(
            ASSIST_V3_REQUESTS,
            ("Help", "Pain", "Water", "Food", "Toilet", "Medicine", "Yes", "No", "Family"),
        )
        self.assertEqual(resolve_canonical_request_type("Meal"), ("Food", "Meal"))
        self.assertEqual(resolve_canonical_request_type("Washroom"), ("Toilet", "Washroom"))
        self.assertEqual(resolve_canonical_request_type("Assistance"), ("Help", "Assistance"))
        self.assertEqual(resolve_canonical_request_type("Emergency help"), ("Help", "Emergency help"))
        self.assertEqual(resolve_canonical_request_type("Medicine request"), ("Medicine", "Medicine request"))

        with TemporaryDirectory() as directory:
            db = Path(directory) / "p15_requests.db"
            store = LocalIoTStateStore(db_path=db, duplicate_window_s=10.0)
            for idx, req_name in enumerate(ASSIST_V3_REQUESTS):
                ok, reason, rec = store.submit_request(
                    req_name,
                    request_id=f"req9_{idx}",
                    source="paginated9_gaze",
                    patient_id="p_reach",
                    device_id="chair_01",
                    now_s=100.0 + idx,
                )
                self.assertTrue(ok, f"Failed creating {req_name}: {reason}")
                assert rec is not None
                d = rec.to_dict()
                self.assertEqual(d["canonical_type"], req_name)
                self.assertEqual(d["patient_id"], "p_reach")
                self.assertEqual(d["device_id"], "chair_01")
                self.assertTrue(d["label_en"])
                self.assertTrue(d["label_hi"])
                self.assertEqual(d["delivery_state"], "DELIVERED")
                self.assertEqual(d["acknowledgement_state"], "PENDING")
                self.assertEqual(d["resolution_state"], "OPEN")

            # Cross-alias duplicate prevention: Food/Water/Toilet/Help already pending
            ok_alias, reason_alias, _ = store.submit_request("Meal", now_s=104.5)
            self.assertFalse(ok_alias)
            self.assertEqual(reason_alias, "duplicate_active_request")

            # Help & Pain create urgent supervisor alerts & lock mobility
            self.assertTrue(store.supervisor.mobility_locked)
            sup_types = {e["event_type"] for e in store.supervisor.snapshot()["events"]}
            self.assertIn("HELP_REQUEST", sup_types)
            self.assertIn("PAIN_REQUEST", sup_types)

            # Persistence and restoration across restart
            restarted = LocalIoTStateStore(db_path=db)
            self.assertEqual(len(restarted.snapshot()["requests"]), 9)
            self.assertTrue(restarted.supervisor.mobility_locked)

    def test_paginated9_navigation_dwell_presets_look_away_rest_eyes_and_grid9_gate(self):
        store = LocalIoTStateStore()
        ui = PatientCommunicationController(layout_mode="paginated9", iot_store=store, auto_scan_pages=False)
        self.assertEqual(DWELL_PRESETS_S, (1.0, 1.5, 2.5))
        self.assertEqual(ui.set_dwell_preset(1.0), 1.0)
        self.assertEqual(ui.cycle_dwell_preset(), 1.5)
        self.assertEqual(ui.cycle_dwell_preset(), 2.5)
        self.assertEqual(ui.cycle_dwell_preset(), 1.0)

        # Look-away cancellation clears dwell
        first_btn = ui.buttons[0]
        b_xy = (0.5 * (first_btn.x1 + first_btn.x2), 0.5 * (first_btn.y1 + first_btn.y2))
        ui.step_cursor(b_xy, tracking_state="ACTIVE", dt_s=0.1)
        ui.step_cursor(b_xy, tracking_state="ACTIVE", dt_s=0.5)
        self.assertGreater(ui.dwell_elapsed_s, 0.0)
        ui.step_cursor((1.2, 0.5), tracking_state="ACTIVE", dt_s=0.1)
        self.assertEqual(ui.dwell_elapsed_s, 0.0)

        # Accessible Next Page tile via gaze dwell traverses all 9 options
        seen_labels = set()
        for _ in range(3):
            for b in ui.buttons[:3]:
                seen_labels.add(b.label)
            nxt_btn = next(b for b in ui.buttons if b.request_type == "__NEXT_PAGE__")
            n_xy = (0.5 * (nxt_btn.x1 + nxt_btn.x2), 0.5 * (nxt_btn.y1 + nxt_btn.y2))
            ui.step_cursor(n_xy, tracking_state="ACTIVE", dt_s=0.1)
            ui.step_cursor(n_xy, tracking_state="ACTIVE", dt_s=1.0)
        self.assertEqual(seen_labels, set(ASSIST_V3_REQUESTS))

        # Rest Eyes mode: rapid toggles, blocks gaze, gaze cannot exit, non-gaze resumes cleanly
        ui.step_cursor(b_xy, tracking_state="ACTIVE", dt_s=0.5)
        for _ in range(4):
            ui.enter_rest_eyes()
            self.assertTrue(ui.rest_eyes_mode)
            self.assertEqual(ui.dwell_elapsed_s, 0.0)
            self.assertFalse(ui.exit_rest_eyes(trigger="gaze"))
            ui.step_cursor(b_xy, tracking_state="ACTIVE", dt_s=1.5)
            self.assertIsNone(ui.pending_confirmation)
            self.assertTrue(ui.exit_rest_eyes(trigger="non_gaze_user", source="spacebar"))
            self.assertFalse(ui.rest_eyes_mode)

        # Grid9 strictly gated against 4-quadrant calibration
        ui.set_layout_mode("grid9")
        ui.set_experimental_grid9_calibrated(True, calibration_point_count=4, source="4quadrant")
        self.assertFalse(ui.is_grid9_gaze_ready())
        g_btn = ui.buttons[0]
        g_xy = (0.5 * (g_btn.x1 + g_btn.x2), 0.5 * (g_btn.y1 + g_btn.y2))
        ui.step_cursor(g_xy, tracking_state="ACTIVE", dt_s=1.5)
        self.assertIsNone(ui.pending_confirmation)
        ui.set_experimental_grid9_calibrated(True, calibration_point_count=9, source="continuous_2d")
        self.assertTrue(ui.is_grid9_gaze_ready())
        frame = render_patient_communication_screen(ui, width=960, height=720, cursor_xy=g_xy)
        self.assertEqual(frame.shape, (720, 960, 3))

    def test_bilingual_speech_queue_and_event_deduplication(self):
        spoken_calls = []
        status = SpeechBackendStatus(
            available=True, backend_name="mock", binary_path="/bin/true", hindi_supported=True, detail="mock"
        )
        svc = SpeechQueueService(
            enabled=True,
            language="en",
            volume=0.8,
            repeat_cooldown_s=5.0,
            speak_fn=lambda txt, lang, vol: spoken_calls.append((txt, lang, vol)) or True,
            status_override=status,
        )
        self.addCleanup(svc.stop)
        self.assertTrue(svc.speak_request("Water", event_id="req_1"))
        # Same event ID blocked even if force/reply repeated
        self.assertFalse(svc.speak_request("Water", event_id="req_1"))
        self.assertTrue(svc.speak_caregiver_reply("Someone is coming", event_id="rep_1"))
        self.assertFalse(svc.speak_caregiver_reply("Someone is coming", event_id="rep_1"))
        svc.language = "hi"
        self.assertTrue(svc.speak_request("Water", event_id="req_2"))
        self.assertTrue(svc.speak_caregiver_reply("Someone is coming", event_id="rep_2"))
        svc.set_muted(True)
        self.assertFalse(svc.speak_request("Help", event_id="req_3"))
        svc.set_muted(False)
        svc.set_volume(0.5)
        self.assertEqual(svc.volume, 0.5)
        svc.flush(timeout_s=1.0)
        self.assertEqual(len(spoken_calls), 4)
        self.assertIn("water", spoken_calls[0][0].lower())
        self.assertEqual(spoken_calls[1][0], "Someone is coming")
        self.assertEqual(spoken_calls[2][1], "hi")

    def test_caregiver_v3_replies_resolution_reconnection_and_multi_session(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "care_v3.db"
            store = LocalIoTStateStore(db_path=db, heartbeat_timeout_s=2.0)
            spoken = []
            patient = PatientCommunicationController(
                layout_mode="focus4",
                iot_store=store,
                enable_tts=True,
                tts_fn=lambda txt: spoken.append(txt) or True,
            )
            srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store, enable_experimental_controls=True)
            srv.start(background=True)
            self.addCleanup(srv.stop)

            # Patient submits Water
            patient.trigger_button("Water")
            patient.trigger_button("Water")
            req_id = patient.active_request_id
            assert req_id is not None

            # Multiple browser/API sessions check state, reply, ack, resolve
            c1, s1 = _http_json(f"{srv.url}/api/state")
            c2, s2 = _http_json(f"{srv.url}/api/state")
            self.assertEqual(c1, 200)
            self.assertEqual(c2, 200)
            self.assertEqual(s1["latest_request"]["request_id"], req_id)
            self.assertEqual(s2["reply_presets"], list(CAREGIVER_REPLY_PRESETS))

            # Caregiver sends reply -> patient UI polls and receives reply + speaks once
            rc, r_body = _http_json(
                f"{srv.url}/api/requests/{req_id}/reply",
                method="POST",
                payload={"message": "Someone is coming", "sent_by": "nurse_a"},
            )
            self.assertEqual(rc, 200)
            self.assertEqual(r_body["reply"]["message"], "Someone is coming")
            patient.poll_caregiver_feedback(now_s=10.0)
            patient.poll_caregiver_feedback(now_s=11.0)
            self.assertEqual(patient.latest_reply_message, "Someone is coming")
            self.assertEqual(sum(1 for x in spoken if "Someone is coming" in x), 1)

            # Duplicate ack blocked with 409, resolution succeeds with RESOLVED
            ac_dup, _ = _http_json(f"{srv.url}/api/requests/{req_id}/ack", method="POST", payload={})
            self.assertEqual(ac_dup, 409)
            res_c, res_b = _http_json(
                f"{srv.url}/api/requests/{req_id}/resolve",
                method="POST",
                payload={"resolved_by": "nurse_a", "note": "Water given"},
            )
            self.assertEqual(res_c, 200)
            self.assertEqual(res_b["request"]["status"], RequestStatus.RESOLVED.value)
            self.assertEqual(res_b["request"]["resolution_state"], "RESOLVED")

            # Reminder configuration via dashboard
            rem_c, rem_b = _http_json(
                f"{srv.url}/api/reminders",
                method="POST",
                payload={"title": "Water check-in", "interval_min": 45},
            )
            self.assertEqual(rem_c, 201)
            self.assertEqual(rem_b["reminder"]["title"], "Water check-in")

            # Persistence across restart after refresh/reload
            reloaded = LocalIoTStateStore(db_path=db)
            reqs = reloaded.snapshot()["requests"]
            self.assertEqual(reqs[0]["status"], "RESOLVED")
            self.assertEqual(reqs[0]["caregiver_reply"], "Someone is coming")
