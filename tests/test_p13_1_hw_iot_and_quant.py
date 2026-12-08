"""Unit tests for P13.1 Tasks 3-5, 11-13: Personalized DS-CNN Collector, Pi Diagnostics, Mock ESP32 & IoT Sync."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.diagnose_pi_runtime import run_diagnostics
from src.control.commands import CommandPacket, WheelchairCommand
from src.gaze.personalized_dataset import (
    PersonalizedGazeSample,
    compress_encoder_embedding,
    evaluate_personalized_gaze_sessions,
)
from src.hardware import MockESP32SerialDevice, SerialESP32MotorDriver
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH


class TestP13_1HardwareIoTAndQuant(unittest.TestCase):
    def test_pi_hardware_diagnostic_probes_structure_and_honesty(self) -> None:
        rep = run_diagnostics(DEFAULT_PI_CONFIG_PATH, probe_camera=False)
        self.assertIn("hardware_probes", rep)
        hw = rep["hardware_probes"]
        self.assertIn("cpu_temperature_c", hw)
        self.assertIn("memory_mb", hw)
        self.assertIn("display", hw)
        self.assertIn("power_throttling", hw)
        self.assertIn("esp32_serial_candidates", hw)
        self.assertEqual(rep["runtime_safety_check"]["null_frame_physical_cmd"], "STOP")
        self.assertFalse(rep["runtime_safety_check"]["hardware_motors_enabled"])

    def test_mock_esp32_loopback_watchdog_crc_and_estop(self) -> None:
        dev = MockESP32SerialDevice(default_ttl_ms=250)
        drv = SerialESP32MotorDriver(
            ttl_ms=250,
            hardware_enabled=False,
            transport_writer=lambda wire: dev.receive_wire_line(wire, now_ms=1000),
        )
        # Hardware-enabled remains strictly forbidden
        with self.assertRaises(PermissionError):
            SerialESP32MotorDriver(hardware_enabled=True)

        # Sending non-STOP packet still emits safe STOP frame on wire
        drv.send_command(
            CommandPacket(
                command=WheelchairCommand.FORWARD,
                reason="test",
                confidence=0.95,
                timestamp_s=1.0,
                emergency_stop=False,
            )
        )
        self.assertEqual(dev.active_command, WheelchairCommand.STOP)
        self.assertEqual(len(dev.accepted_frames), 1)

        # Watchdog timeout expiry > 250ms enforces STOP
        self.assertEqual(dev.poll_watchdog(1100), WheelchairCommand.STOP)
        self.assertEqual(dev.poll_watchdog(1400), WheelchairCommand.STOP)
        self.assertEqual(dev.last_reason, "watchdog_ttl_expired")

        # Corrupted CRC frame rejected safely
        dev.receive_wire_line('{"proto":"nrl_argus_uart_v1","type":"CMD","seq":9,"ts_ms":1,"ttl_ms":200,"cmd":"FORWARD","estop":false,"crc16":"DEAD"}', now_ms=1500)
        self.assertEqual(len(dev.rejected_lines), 1)
        self.assertEqual(dev.active_command, WheelchairCommand.STOP)

        # Emergency stop latches until reset
        drv.emergency_stop()
        self.assertTrue(dev.estop_latched)
        self.assertEqual(dev.active_command, WheelchairCommand.STOP)
        dev.reset_estop()
        self.assertFalse(dev.estop_latched)
        drv.close()

    def test_caregiver_priority_sorting_and_offline_request_reconnect_flush(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=5.0)
        store.submit_request("Water", request_id="r_norm", now_s=10.0)
        store.submit_request("Emergency help", request_id="r_high", now_s=11.0)
        snap = store.snapshot(now_s=12.0)
        self.assertEqual(snap["requests"][0]["request_id"], "r_high")
        self.assertEqual(snap["requests"][0]["priority"], "HIGH")

        # Offline queue in PatientCommunicationController auto-flushes on reconnect
        srv = CaregiverDashboardServer(port=0, store=store, enable_lan=False)
        srv.start(background=True)
        try:
            url = srv.url
            # Simulate offline server URL first -> queues offline request
            ctrl = PatientCommunicationController(dashboard_url="http://127.0.0.1:1", enable_tts=False)
            ctrl.trigger_button("Meal")
            ctrl.trigger_button("Meal")
            self.assertEqual(len(ctrl._offline_request_queue), 1)
            self.assertIn("OFFLINE QUEUED", ctrl.caregiver_feedback)

            # Reconnect dashboard_url -> poll flushes queued request cleanly
            ctrl.dashboard_url = url
            ctrl.poll_caregiver_feedback(now_s=100.0, min_interval_s=0.0)
            self.assertEqual(len(ctrl._offline_request_queue), 0)
            self.assertIsNotNone(ctrl.active_request_id)
            self.assertEqual(ctrl.active_request_type, "Meal")
        finally:
            srv.stop()

    def test_personalized_hybrid_ds_cnn_embedding_feature_mode(self) -> None:
        emb = compress_encoder_embedding([float(i) * 0.01 for i in range(288)], out_dim=16)
        self.assertIsNotNone(emb)
        assert emb is not None
        self.assertEqual(len(emb), 16)

        import numpy as np

        rng = np.random.default_rng(7)
        samples = []
        for idx, (tx, ty) in enumerate([(0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8), (0.5, 0.5)] * 6):
            role = "val" if idx >= 24 else "fit"
            gx, gy = (tx - 0.5) * 0.5, (ty - 0.5) * 0.5
            samples.append(
                PersonalizedGazeSample(
                    participant_id="p001",
                    session_id="s01" if idx < 15 else "s02",
                    split_role=role,
                    target_name=f"T{idx}",
                    target_x=tx,
                    target_y=ty,
                    iris_rel_x=0.5 + gx * 0.3,
                    iris_rel_y=0.5 + gy * 0.3,
                    left_ear=0.29,
                    right_ear=0.29,
                    head_yaw_rad=0.01,
                    head_pitch_rad=0.01,
                    head_roll_rad=0.0,
                    backend="gazenet_ds_cnn_onnx",
                    backend_yaw_rad=gx + float(rng.normal(0, 0.01)),
                    backend_pitch_rad=gy + float(rng.normal(0, 0.01)),
                    timestamp_s=float(idx),
                    checkpoint_sha256="78fe9393",
                    ds_cnn_features=[gx, gy] + [0.0] * 14,
                )
            )
        rep = evaluate_personalized_gaze_sessions(samples, feature_mode="hybrid_ds_cnn")
        self.assertIn("independent_xy_ridge", rep["independent_target_comparison"])
        self.assertIn("session_held_out_comparison", rep)


if __name__ == "__main__":
    unittest.main()
