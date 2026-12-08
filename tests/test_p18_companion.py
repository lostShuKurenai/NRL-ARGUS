"""Tests for Milestone P18 (ARGUS Companion, event integration, multi-camera fusion, ESP32 disabled contract)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from src.iot.protocol import LocalIoTStateStore
from src.reach.companion import (
    CompanionExpression,
    ESP32CompanionContract,
    MultiCameraWatchFusion,
    VirtualCompanionController,
    render_companion_badge,
    render_companion_window,
)
from src.reach.events import ReachEvent
from src.reach.speech import SpeechBackendStatus, SpeechQueueService
from src.reach.watch import WatchCueLabel, WatchObservation
import numpy as np


class TestP18Companion(unittest.TestCase):
    def test_companion_events_dedup_reminders_privacy_and_hw_disabled(self) -> None:
        spoken = []
        status = SpeechBackendStatus(True, "mock", "/bin/true", True, "mock")
        speech = SpeechQueueService(
            enabled=True,
            repeat_cooldown_s=0.0,
            speak_fn=lambda txt, lang, vol: spoken.append((txt, lang)) or True,
            status_override=status,
        )
        self.addCleanup(speech.stop)

        comp = VirtualCompanionController(speech_service=speech)
        self.assertFalse(comp.can_control_mobility)
        ok_hw, reason_hw = comp.hardware_contract.send_hardware_frame(CompanionExpression.IDLE, "hi")
        self.assertFalse(ok_hw)
        self.assertEqual(reason_hw, "HARDWARE_DISABLED")

        # Event lifecycle + dedup
        self.assertEqual(
            comp.handle_event(ReachEvent(event_type="REQUEST_CREATED", event_id="ev1", payload={"request_type": "Water"})),
            CompanionExpression.REQUEST_RECEIVED,
        )
        # Duplicate event_id suppressed cleanly
        comp.handle_event(ReachEvent(event_type="REQUEST_CREATED", event_id="ev1", payload={"request_type": "Water"}))
        self.assertEqual(
            comp.handle_event(ReachEvent(event_type="CAREGIVER_REPLY", event_id="ev2", payload={"message": "Someone is coming"})),
            CompanionExpression.CAREGIVER_REPLY_RECEIVED,
        )
        comp.schedule_reminder("med1", "Medicine check-in", "Gentle reminder: time to check medicine schedule", kind="medicine")
        rem = comp.deliver_next_reminder()
        self.assertIsNotNone(rem)
        self.assertEqual(comp.expression, CompanionExpression.REMINDER)

        self.assertEqual(
            comp.handle_event(ReachEvent(event_type="URGENT_ALERT_CREATED", event_id="ev3", payload={"safety_type": "HELP_REQUEST"})),
            CompanionExpression.ALERT,
        )
        self.assertEqual(
            comp.handle_event(ReachEvent(event_type="URGENT_ALERT_RESOLVED", event_id="ev4", payload={})),
            CompanionExpression.IDLE,
        )
        self.assertEqual(
            comp.handle_event(ReachEvent(event_type="DEVICE_OFFLINE", event_id="ev5")),
            CompanionExpression.OFFLINE,
        )

        # Privacy mode suppresses announcements
        comp.set_privacy_mode(True)
        self.assertEqual(comp.expression, CompanionExpression.PRIVACY_MODE)
        self.assertFalse(comp.announce("Should not speak", event_id="ev6"))
        comp.set_privacy_mode(False)

        speech.flush(timeout_s=1.0)
        self.assertEqual(len(spoken), 4)

        # Rendering checks across expressions
        for expr in CompanionExpression:
            comp.expression = expr
            win = render_companion_window(comp, width=800, height=480, phase_s=1.0)
            self.assertEqual(win.shape, (480, 800, 3))
        badge_canvas = np.zeros((300, 400, 3), dtype=np.uint8)
        render_companion_badge(badge_canvas, comp)

    def test_store_snapshot_sync_does_not_replay_stale_requests(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=10.0)
        store.record_heartbeat({}, now_s=1.0)
        store.submit_request("Water", request_id="old_req", now_s=1.0)
        comp = VirtualCompanionController()
        # Initial sync baselines old_req without speaking/replaying stale requests
        comp.sync_from_store_snapshot(store.snapshot(now_s=2.0), now_s=2.0)
        self.assertEqual(len(comp.history), 0)
        # New request triggers announcement
        store.record_heartbeat({}, now_s=6.0)
        store.submit_request("Food", request_id="new_req", now_s=5.0)
        comp.sync_from_store_snapshot(store.snapshot(now_s=6.0), now_s=6.0)
        self.assertEqual(len(comp.history), 1)
        self.assertEqual(comp.expression, CompanionExpression.REQUEST_RECEIVED)

    def test_multi_camera_fusion_never_suppresses_single_camera_urgent_event(self) -> None:
        fusion = MultiCameraWatchFusion()
        cam_a = WatchObservation(cue=WatchCueLabel.NONE, confidence=0.0, source_type="room_camera")
        cam_b = WatchObservation(cue=WatchCueLabel.POSSIBLE_FALL, confidence=0.87, simulated=True, source_type="companion_camera", detail="Fall cue")
        fused = fusion.fuse(cam_a, cam_b)
        self.assertEqual(fused.cue, WatchCueLabel.POSSIBLE_FALL)
        self.assertIn("companion_camera", fused.source_type)

    def test_run_companion_headless_demo_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/run_companion.py", "--demo", "--headless", "--max-frames", "2"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = json.loads(proc.stdout)
        self.assertFalse(out["can_control_mobility"])
        self.assertFalse(out["hardware_enabled"])


if __name__ == "__main__":
    unittest.main()
