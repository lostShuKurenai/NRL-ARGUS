"""Regression and replay tests for Milestone P17 (ARGUS Watch, Camera Health, and Safety Supervisor)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.request import urlopen

import numpy as np

from scripts.run_watch_replay import run_watch_replay_suite
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.protocol import LocalIoTStateStore
from src.reach.events import SafetyEventState, SafetyEventType
from src.reach.supervisor import CLINICIAN_CARE_PLAN_PLACEHOLDER, SafetyEventSupervisor
from src.reach.watch import (
    ARGUSWatchMonitor,
    CameraHealthMonitor,
    NoResponseMonitor,
    PoseHeuristicFallDetector,
    RecordedVideoWatchSource,
    ReplayWatchBackend,
    RepetitiveMotionAnalyzer,
    SimulatedWatchSource,
    WatchCueLabel,
    WatchObservation,
    WatchSourceType,
)
from src.runtime.app_state import AppMode, CentralApplicationController


class TestP17WatchAndSupervisor(unittest.TestCase):
    def test_watch_replay_suite_all_scenarios_and_labels(self) -> None:
        res = run_watch_replay_suite()
        self.assertEqual(res["camera_health_checks"]["clear"], "OK")
        self.assertEqual(res["camera_health_checks"]["dark_covered"], "CAMERA_BLOCKED")
        self.assertEqual(res["camera_health_checks"]["frozen_frames"], "CAMERA_BLOCKED")
        self.assertEqual(res["camera_health_checks"]["offline"], "CAMERA_OFFLINE")
        self.assertTrue(res["fall_heuristic"]["transfer_suppressed"])
        self.assertTrue(res["fall_heuristic"]["rapid_descent_confirmed"])
        self.assertTrue(res["repetitive_motion_experimental"]["oscillation_detected"])
        self.assertTrue(res["no_response_workflow"]["camera_unavailable_stays_unknown"])
        self.assertEqual(res["no_response_workflow"]["expired_checkin_cue"], "NO_RESPONSE")
        self.assertTrue(res["stillness_suppressed"])
        self.assertTrue(res["mobility_locked"])
        self.assertGreaterEqual(res["active_urgent_count"], 2)

    def test_camera_failure_never_triggers_medical_event_and_recovers(self) -> None:
        sup = SafetyEventSupervisor(dedup_window_s=0.0)
        watch = ARGUSWatchMonitor(supervisor=sup)
        obs_off = watch.step(None, timestamp_s=1.0, now_monotonic_s=1.0)
        self.assertEqual(obs_off.cue, WatchCueLabel.CAMERA_OFFLINE)
        # Camera failure does NOT lock mobility or emit medical alert
        self.assertFalse(sup.mobility_locked)
        self.assertEqual({e["event_type"] for e in sup.snapshot()["events"]}, {"CAMERA_OFFLINE"})

        # Frozen identical frames trigger CAMERA_BLOCKED, not medical event
        rng = np.random.default_rng(7)
        frozen = rng.integers(70, 190, size=(64, 64, 3), dtype=np.uint8)
        for i in range(9):
            obs = watch.step(frozen, timestamp_s=2.0 + i * 0.1, now_monotonic_s=2.0 + i * 0.1)
        self.assertEqual(obs.cue, WatchCueLabel.CAMERA_BLOCKED)
        self.assertFalse(sup.mobility_locked)

        # Latency & backoff helpers
        cm = CameraHealthMonitor(max_latency_ms=100.0)
        self.assertEqual(cm.assess(rng.integers(70, 190, size=(64, 64, 3), dtype=np.uint8), now_s=1.0, inference_latency_ms=150.0)[0], "DEGRADED_LATENCY")
        self.assertEqual(cm.next_reconnect_delay_s(), 0.5)
        self.assertEqual(cm.next_reconnect_delay_s(), 1.0)

    def test_multiple_simultaneous_urgent_alerts_ack_resolve_and_restart(self) -> None:
        with TemporaryDirectory() as td:
            db = Path(td) / "p17_sup.db"
            store = LocalIoTStateStore(db_path=db, supervisor=SafetyEventSupervisor(dedup_window_s=0.0))
            ctrl = CentralApplicationController(supervisor=store.supervisor)
            self.addCleanup(ctrl.shutdown)
            ctrl.switch_mode(AppMode.MOBILITY_SIM)

            _, _, ev_fall = store.inject_simulated_safety_event("POSSIBLE_FALL")
            _, _, ev_seiz = store.inject_simulated_safety_event("POSSIBLE_SEIZURE")
            assert ev_fall is not None and ev_seiz is not None
            self.assertFalse(ctrl.arm_mobility())

            # Resolving one event must NOT unlock while second urgent event remains
            store.acknowledge_safety_event(ev_fall["event_id"])
            self.assertFalse(ctrl.arm_mobility())
            store.resolve_safety_event(ev_fall["event_id"])
            self.assertTrue(store.supervisor.mobility_locked)
            self.assertFalse(ctrl.arm_mobility())

            # Reloading across restart preserves unresolved lock
            reloaded = LocalIoTStateStore(db_path=db)
            self.assertTrue(reloaded.supervisor.mobility_locked)
            reloaded.resolve_safety_event(ev_seiz["event_id"])
            self.assertFalse(reloaded.supervisor.mobility_locked)
            # Still disarmed after resolving last alert
            ctrl2 = CentralApplicationController(supervisor=reloaded.supervisor)
            self.addCleanup(ctrl2.shutdown)
            self.assertEqual(ctrl2.state_machine.state.value, "DISARMED")
            self.assertIn("PLACEHOLDER", reloaded.supervisor.snapshot()["clinician_care_plan_placeholder"])

    def test_watch_dashboard_endpoint_exposes_events_without_raw_video(self) -> None:
        store = LocalIoTStateStore()
        obs = WatchObservation(
            cue=WatchCueLabel.POSSIBLE_FALL,
            confidence=0.85,
            simulated=True,
            source_type=WatchSourceType.RECORDED_VIDEO.value,
            detail="Recorded replay cue",
        )
        self.assertEqual(obs.origin_label, "SIMULATED")
        store.update_watch_status(obs.to_dict())
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        self.addCleanup(srv.stop)
        with urlopen(f"{srv.url}/api/watch", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.assertFalse(data["raw_video_streamed"])
        self.assertEqual(data["watch_status"]["cue"], "POSSIBLE_FALL")

        src = SimulatedWatchSource([np.zeros((8, 8, 3), dtype=np.uint8)], source_type=WatchSourceType.SIMULATED_STREAM)
        self.assertIsNotNone(src.read_frame())
        self.assertIsNone(src.read_frame())
        rec_src = RecordedVideoWatchSource("nonexistent.mp4")
        self.assertTrue(rec_src.is_recorded)
        self.assertFalse(rec_src.is_simulated)


if __name__ == "__main__":
    unittest.main()
