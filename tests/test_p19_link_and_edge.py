"""Tests for Milestone P19 (MQTT nested/security validation, ESP32 sensors/seq/stale, profiles, Pi bundle)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from scripts.package_pi_deployment import build_pi_runtime_bundle, verify_pi_bundle_completeness
from src.control.commands import WheelchairCommand
from src.hardware.esp32_protocol import ESP32SensorTelemetry, ESP32SerialFrame, MockESP32SerialDevice, PROTOCOL_VERSION
from src.iot.protocol import LocalIoTStateStore
from src.reach.mqtt_transport import (
    ArgusLinkMQTTBridge,
    MQTTBrokerConfig,
    MQTTEnvelope,
    MockMQTTTransport,
    PahoMQTTTransport,
)


class TestP19LinkAndEdge(unittest.TestCase):
    def test_mqtt_nested_forbidden_keys_expiry_topic_acl_and_reconnect_flush(self) -> None:
        store = LocalIoTStateStore()
        cfg = MQTTBrokerConfig(patient_id="p1", device_id="chair-1", max_message_age_s=15.0, max_queue_size=4)
        transport = MockMQTTTransport(cfg)
        bridge = ArgusLinkMQTTBridge(store=store, transport=transport, config=cfg)

        # Offline buffering & bounded queue
        ok_off, ev_off = bridge.publish_event(bridge.topics.request, {"request_type": "Water"})
        self.assertFalse(ok_off)
        self.assertEqual(transport.buffered_count(), 1)
        self.assertTrue(bridge.start())
        self.assertEqual(transport.buffered_count(), 0)

        # Nested forbidden keys rejected in both publish and incoming
        with self.assertRaises(ValueError):
            bridge.publish_event(bridge.topics.request, {"nested": {"motor_pwm": 100}})
        nested_bad = MQTTEnvelope(
            topic=bridge.topics.reply,
            timestamp_s=time.time(),
            payload={"action": "ack_request", "nested": [{"raw_landmarks": [1, 2]}]},
        ).to_json()
        transport.inject_incoming(bridge.topics.reply, nested_bad)
        self.assertTrue(any("forbidden_control_or_biometric_keys" in r["reason"] for r in bridge.rejected_log))

        # Expired message rejected
        now = time.time()
        exp_env = MQTTEnvelope(
            topic=bridge.topics.reply,
            timestamp_s=now,
            expires_at_s=now - 5.0,
            payload={"action": "resume_rest_eyes"},
        ).to_json()
        transport.inject_incoming(bridge.topics.reply, exp_env)
        self.assertTrue(any(r["reason"] == "expired_message_rejected" for r in bridge.rejected_log))

        # Unauthorized topic prefix rejected
        other_env = MQTTEnvelope(topic="argus/other_patient/reply", timestamp_s=now, payload={"action": "resume_rest_eyes"}).to_json()
        ok_v, reason_v, _ = bridge._validate_envelope("argus/other_patient/reply", other_env, retained=False, now_epoch_s=now)
        self.assertFalse(ok_v)
        self.assertEqual(reason_v, "unauthorized_topic_prefix")

        # Retained & inbound /chair rejected
        ret_env = MQTTEnvelope(topic=bridge.topics.reply, timestamp_s=now, retained=True, payload={"action": "resume_rest_eyes"}).to_json()
        transport.inject_incoming(bridge.topics.reply, ret_env, retained=True)
        self.assertTrue(any(r["reason"] == "retained_message_rejected" for r in bridge.rejected_log))
        transport.inject_incoming(bridge.topics.chair, MQTTEnvelope(topic=bridge.topics.chair, timestamp_s=now, payload={"cmd": "FORWARD"}).to_json())
        self.assertTrue(any(r["reason"] == "inbound_mobility_topic_forbidden" for r in bridge.rejected_log))

        # Valid reply resume_rest_eyes accepted once; duplicate event_id rejected
        good_env = MQTTEnvelope(event_id="rep_ok_1", topic=bridge.topics.reply, timestamp_s=now, payload={"action": "resume_rest_eyes"}).to_json()
        transport.inject_incoming(bridge.topics.reply, good_env)
        self.assertTrue(store.rest_eyes_resume_requested)
        transport.inject_incoming(bridge.topics.reply, good_env)
        self.assertTrue(any(r["reason"] == "duplicate_event_id" for r in bridge.rejected_log))
        self.assertIsInstance(PahoMQTTTransport.is_library_available(), bool)

    def test_esp32_mock_duplicate_seq_stale_and_obstacle_drop_sensors(self) -> None:
        dev = MockESP32SerialDevice(default_ttl_ms=250)
        f1 = ESP32SerialFrame(PROTOCOL_VERSION, "CMD", seq=1, ts_ms=1000, ttl_ms=250, cmd="FORWARD", estop=False).to_wire_line()
        self.assertEqual(dev.receive_wire_line(f1, now_ms=1050), WheelchairCommand.FORWARD)

        # Duplicate seq rejected -> STOP
        self.assertEqual(dev.receive_wire_line(f1, now_ms=1060), WheelchairCommand.STOP)
        self.assertEqual(dev.last_reason, "duplicate_or_stale_seq")

        # Stale frame rejected -> STOP
        f2_stale = ESP32SerialFrame(PROTOCOL_VERSION, "CMD", seq=2, ts_ms=100, ttl_ms=250, cmd="FORWARD", estop=False).to_wire_line()
        self.assertEqual(dev.receive_wire_line(f2_stale, now_ms=1000), WheelchairCommand.STOP)
        self.assertEqual(dev.last_reason, "stale_packet_rejected")

        # Front obstacle triggers STOP
        f3 = ESP32SerialFrame(PROTOCOL_VERSION, "CMD", seq=3, ts_ms=1100, ttl_ms=250, cmd="FORWARD", estop=False).to_wire_line()
        dev.update_sensors(ESP32SensorTelemetry(front_obstacle_cm=25.0))
        self.assertEqual(dev.receive_wire_line(f3, now_ms=1120), WheelchairCommand.STOP)
        self.assertIn("front_obstacle_stop", dev.last_reason)

        # Drop sensor triggers STOP
        f4 = ESP32SerialFrame(PROTOCOL_VERSION, "CMD", seq=4, ts_ms=1200, ttl_ms=250, cmd="BACKWARD", estop=False).to_wire_line()
        dev.update_sensors(ESP32SensorTelemetry(front_obstacle_cm=200.0, rear_drop_detected=True))
        self.assertEqual(dev.receive_wire_line(f4, now_ms=1220), WheelchairCommand.STOP)
        self.assertEqual(dev.last_reason, "drop_sensor_stop")

    def test_profiles_and_pi_bundle_completeness_and_sha256(self) -> None:
        cfg = json.loads(Path("configs/argus_reach_profiles.json").read_text(encoding="utf-8"))
        for req_profile in (
            "desktop_integrated_webcam",
            "desktop_communication_only",
            "desktop_mobility_sim",
            "desktop_watch_replay",
            "pi4_single_device",
            "pi4_mobility_sim",
            "pi4_distributed_chair",
            "pi4_distributed_room_watch",
            "companion_only",
        ):
            self.assertIn(req_profile, cfg["profiles"])
            self.assertFalse(cfg["profiles"][req_profile]["physical_motors_enabled"])

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pi_bundle"
            meta = build_pi_runtime_bundle(out_dir, overwrite=True)
            check = verify_pi_bundle_completeness(out_dir)
            self.assertTrue(check["valid"], msg=str(check))
            self.assertEqual(check["missing_files"], [])
            self.assertEqual(check["hash_mismatches"], [])
            self.assertEqual(check["missing_launch_scripts"], [])
            self.assertLess(meta["total_mb"], 25.0)


if __name__ == "__main__":
    unittest.main()
