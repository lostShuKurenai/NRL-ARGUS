"""Unit tests for 2D simulator, localhost caregiver dashboard, IoT protocol, and ESP32 contract."""

import json
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.benchmark_eye_gaze import run_deterministic_eye_scenarios
from scripts.benchmark_multimodal import run_deterministic_multimodal_suite
from scripts.run_simulator import render_simulator_canvas
from src.control import CommandPacket, WheelchairCommand
from src.hardware import ESP32SerialFrame, SerialESP32MotorDriver
from src.iot import (
    CaregiverDashboardServer,
    LocalIoTStateStore,
    RequestStatus,
    SUPPORTED_CAREGIVER_REQUESTS,
)
from src.sim import DifferentialDriveSimulator, ObstacleRect, SimulatorConfig


def _http_post(url: str, body: dict) -> tuple[int, dict]:
    req = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


class TestSimulatorIoTAndHardwareContracts(unittest.TestCase):
    """Covers TASK 2/3/4/5/6 software modules without physical motors or external network."""

    def test_differential_drive_simulator_kinematics_collision_and_estop(self) -> None:
        obs = (ObstacleRect(2.1, 2.0, 3.0, 3.0, "wall_box"),)
        sim = DifferentialDriveSimulator(
            SimulatorConfig(arena_width_m=8.0, arena_height_m=6.0),
            obstacles=obs,
            start_x_m=1.0,
            start_y_m=2.5,
            start_theta_rad=0.0,
        )
        # Disarmed must not move
        s0 = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=False, emergency_stop=False)
        self.assertEqual(s0.active_command, WheelchairCommand.STOP)
        self.assertEqual(s0.x_m, 1.0)

        # Armed moves forward and updates wheels + trajectory
        for _ in range(10):
            s1 = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=False)
        self.assertGreater(s1.x_m, 1.5)
        self.assertGreater(len(s1.trajectory), 1)
        self.assertGreater(s1.left_wheel_angle_rad, 0.0)

        # Predictive collision guard stops before entering obstacle
        for _ in range(20):
            s_col = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=False)
        self.assertTrue(s_col.collision_prevented)
        self.assertEqual(s_col.active_command, WheelchairCommand.STOP)
        self.assertEqual(s_col.collision_reason, "obstacle:wall_box")

        # E-STOP and reset work cleanly
        s_estop = sim.step(WheelchairCommand.BACKWARD, 0.1, simulated_armed=True, emergency_stop=True)
        self.assertTrue(s_estop.emergency_stop)
        self.assertEqual(s_estop.active_command, WheelchairCommand.STOP)
        sim.reset_pose()
        self.assertEqual(sim.snapshot().x_m, 1.0)

        # Render 1200x900 canvas cleanly
        canvas = render_simulator_canvas(sim, width=1200, height=900)
        self.assertEqual(canvas.shape, (900, 1200, 3))

    def test_caregiver_dashboard_localhost_iot_dedup_ack_and_motor_block(self) -> None:
        with self.assertRaises(ValueError):
            CaregiverDashboardServer(host="0.0.0.0", port=8765)

        store = LocalIoTStateStore(heartbeat_timeout_s=0.35, duplicate_window_s=5.0)
        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        try:
            # Forbidden landmark / image telemetry must be rejected
            bad_code, _ = _http_post(f"{srv.url}/api/heartbeat", {"raw_landmarks": [[0, 0, 0]]})
            self.assertEqual(bad_code, 400)

            # Motor control via dashboard is strictly forbidden
            m_code, m_body = _http_post(f"{srv.url}/api/motor", {"command": "FORWARD"})
            self.assertEqual(m_code, 403)
            self.assertEqual(m_body["actual_motor_command"], "STOP")

            # Valid heartbeat sets CONNECTED
            hb_code, _ = _http_post(
                f"{srv.url}/api/heartbeat",
                {
                    "device_id": "test_pi",
                    "seq": 1,
                    "hand_gesture": "open_palm",
                    "eye_state": "OPEN",
                    "gaze_direction": "CENTER",
                    "safety_state": "COMMUNICATION",
                    "simulated_direction": "STOP",
                    "actual_motor_command": "STOP",
                    "fps": 28.0,
                    "inference_latency_ms": 14.5,
                },
            )
            self.assertEqual(hb_code, 200)
            self.assertEqual(store.connection_status()["status"], "CONNECTED")

            # All 8 caregiver request types supported (7 core patient options + Food); duplicate active request blocked
            self.assertEqual(len(SUPPORTED_CAREGIVER_REQUESTS), 8)
            for expected in ("Water", "Meal", "Washroom", "Medicine request", "Assistance", "Repositioning", "Emergency help"):
                self.assertIn(expected, SUPPORTED_CAREGIVER_REQUESTS)
            r_code, r_body = _http_post(
                f"{srv.url}/api/requests",
                {"request_type": "Emergency help", "request_id": "req_e1"},
            )
            self.assertEqual(r_code, 201)
            self.assertTrue(r_body["accepted"])

            dup_code, dup_body = _http_post(
                f"{srv.url}/api/requests",
                {"request_type": "Emergency help"},
            )
            self.assertEqual(dup_code, 409)
            self.assertFalse(dup_body["accepted"])

            ack_code, ack_body = _http_post(
                f"{srv.url}/api/requests/req_e1/ack",
                {"acknowledged_by": "nurse_1"},
            )
            self.assertEqual(ack_code, 200)
            self.assertEqual(ack_body["request"]["status"], RequestStatus.ACKNOWLEDGED.value)

            # Connection-loss detection after heartbeat timeout
            time.sleep(0.45)
            self.assertEqual(store.connection_status()["status"], "DISCONNECTED")
        finally:
            srv.stop()

    def test_esp32_serial_contract_stub_enforces_stop_crc_and_disabled_hardware(self) -> None:
        with self.assertRaises(PermissionError):
            SerialESP32MotorDriver(hardware_enabled=True)

        frames_out = []
        drv = SerialESP32MotorDriver(hardware_enabled=False, transport_writer=frames_out.append)
        # Non-STOP command must be rejected (returns False) and wire frame must stay STOP
        ok_fwd = drv.send_command(
            CommandPacket(command=WheelchairCommand.FORWARD, confidence=0.95, timestamp_s=1.0)
        )
        self.assertFalse(ok_fwd)
        parsed = ESP32SerialFrame.from_wire_line(frames_out[-1])
        self.assertEqual(parsed.cmd, "STOP")
        self.assertEqual(parsed.seq, 1)

        hb = drv.send_heartbeat()
        self.assertIsNotNone(hb)
        self.assertEqual(ESP32SerialFrame.from_wire_line(hb).msg_type, "HEARTBEAT")

        # Tampered CRC rejected
        tampered = hb.replace('"STOP"', '"FORWARD"')
        with self.assertRaises(ValueError):
            ESP32SerialFrame.from_wire_line(tampered)

        drv.close()
        self.assertTrue(drv.closed)
        self.assertEqual(drv.current_command, WheelchairCommand.STOP)

    def test_deterministic_eye_and_multimodal_validation_suites_pass(self) -> None:
        eye_rep = run_deterministic_eye_scenarios()
        self.assertTrue(eye_rep["all_passed"])
        self.assertEqual(eye_rep["physical_motor_command"], "STOP")

        mm_rep = run_deterministic_multimodal_suite()
        self.assertTrue(mm_rep["all_scenarios_passed"])
        self.assertTrue(mm_rep["safety_outcomes"]["only_stop_physical_emitted"])
        self.assertEqual(mm_rep["safety_outcomes"]["final_physical_command"], "STOP")


if __name__ == "__main__":
    unittest.main()
