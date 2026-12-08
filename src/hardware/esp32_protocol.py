"""Pure-software ESP32 UART-over-USB protocol contract and disabled stub driver."""

from dataclasses import dataclass
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import zlib

from src.control.commands import CommandPacket, WheelchairCommand
from src.hardware.base import MotorDriver

PROTOCOL_VERSION = "nrl_argus_uart_v1"
DEFAULT_TTL_MS = 250
MAX_TTL_MS = 500


@dataclass(frozen=True)
class ESP32SensorTelemetry:
    """Simulated / future hardware safety sensor telemetry from ESP32 controller."""

    front_obstacle_cm: float = 200.0
    rear_obstacle_cm: float = 200.0
    front_drop_detected: bool = False
    rear_drop_detected: bool = False
    battery_voltage_v: float = 24.0
    sensor_healthy: bool = True

    def blocks_motion(self, cmd: WheelchairCommand, *, min_obstacle_cm: float = 45.0) -> Tuple[bool, str]:
        if not self.sensor_healthy:
            return True, "sensor_unhealthy_stop"
        if self.front_drop_detected or self.rear_drop_detected:
            return True, "drop_sensor_stop"
        if cmd == WheelchairCommand.FORWARD and self.front_obstacle_cm < min_obstacle_cm:
            return True, f"front_obstacle_stop:{self.front_obstacle_cm:.1f}cm"
        if cmd == WheelchairCommand.BACKWARD and self.rear_obstacle_cm < min_obstacle_cm:
            return True, f"rear_obstacle_stop:{self.rear_obstacle_cm:.1f}cm"
        return False, "ok"


def compute_crc16_hex(payload_without_crc: str) -> str:
    """Compute a deterministic 16-bit checksum hex tag over canonical UTF-8 frame text."""
    crc16 = zlib.crc32(payload_without_crc.encode("utf-8")) & 0xFFFF
    return f"{crc16:04X}"


@dataclass(frozen=True)
class ESP32SerialFrame:
    """Structured serial command/heartbeat frame for future Pi <-> ESP32 transport."""

    proto: str
    msg_type: str
    seq: int
    ts_ms: int
    ttl_ms: int
    cmd: str
    estop: bool

    def to_wire_line(self) -> str:
        body = {
            "proto": self.proto,
            "type": self.msg_type,
            "seq": int(self.seq),
            "ts_ms": int(self.ts_ms),
            "ttl_ms": int(self.ttl_ms),
            "cmd": str(self.cmd),
            "estop": bool(self.estop),
        }
        canonical = json.dumps(body, separators=(",", ":"), sort_keys=True)
        body["crc16"] = compute_crc16_hex(canonical)
        return json.dumps(body, separators=(",", ":"))

    @classmethod
    def from_wire_line(cls, line: str) -> "ESP32SerialFrame":
        obj = json.loads(line.strip())
        if obj.get("proto") != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol version: {obj.get('proto')!r}")
        received_crc = str(obj.pop("crc16", "")).upper()
        canonical = json.dumps(obj, separators=(",", ":"), sort_keys=True)
        expected_crc = compute_crc16_hex(canonical)
        if received_crc != expected_crc:
            raise ValueError(f"CRC mismatch: expected {expected_crc}, got {received_crc}")
        ttl_ms = int(obj["ttl_ms"])
        if ttl_ms <= 0 or ttl_ms > MAX_TTL_MS:
            raise ValueError(f"ttl_ms out of range (1..{MAX_TTL_MS}): {ttl_ms}")
        return cls(
            proto=str(obj["proto"]),
            msg_type=str(obj["type"]),
            seq=int(obj["seq"]),
            ts_ms=int(obj["ts_ms"]),
            ttl_ms=ttl_ms,
            cmd=str(obj["cmd"]),
            estop=bool(obj["estop"]),
        )


class SerialESP32MotorDriver(MotorDriver):
    """Software-only ESP32 protocol encoder stub; physical hardware actuation stays disabled."""

    def __init__(
        self,
        *,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        ttl_ms: int = DEFAULT_TTL_MS,
        hardware_enabled: bool = False,
        transport_writer: Optional[Callable[[str], None]] = None,
    ) -> None:
        if hardware_enabled:
            raise PermissionError(
                "Physical ESP32 hardware actuation is strictly disabled in software-only mode."
            )
        if ttl_ms <= 0 or ttl_ms > MAX_TTL_MS:
            raise ValueError(f"ttl_ms must be in (1, {MAX_TTL_MS}], got {ttl_ms}")
        self.port = port
        self.baudrate = int(baudrate)
        self.ttl_ms = int(ttl_ms)
        self.hardware_enabled = False
        self._transport_writer = transport_writer
        self._seq = 0
        self._closed = False
        self._current_command = WheelchairCommand.STOP
        self.encoded_frames: List[str] = []

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def current_command(self) -> WheelchairCommand:
        return self._current_command

    @property
    def closed(self) -> bool:
        return self._closed

    def _emit_frame(self, *, msg_type: str, cmd: WheelchairCommand, estop: bool) -> str:
        self._seq += 1
        frame = ESP32SerialFrame(
            proto=PROTOCOL_VERSION,
            msg_type=msg_type,
            seq=self._seq,
            ts_ms=int(time.monotonic() * 1000.0),
            ttl_ms=self.ttl_ms,
            cmd=cmd.value,
            estop=estop,
        )
        wire = frame.to_wire_line()
        self.encoded_frames.append(wire)
        if self._transport_writer is not None:
            self._transport_writer(wire)
        return wire

    def send_command(self, packet: CommandPacket) -> bool:
        """Encode packet as STOP-only protocol frame (physical motors disabled)."""
        if self._closed:
            return False
        # Safety gate: physical driver stub refuses non-STOP actuation while hardware_enabled=False.
        safe_cmd = WheelchairCommand.STOP
        self._current_command = safe_cmd
        self._emit_frame(msg_type="CMD", cmd=safe_cmd, estop=bool(packet.emergency_stop))
        return packet.command == WheelchairCommand.STOP

    def send_heartbeat(self) -> Optional[str]:
        """Emit a periodic STOP heartbeat frame for ESP32 watchdog verification."""
        if self._closed:
            return None
        return self._emit_frame(msg_type="HEARTBEAT", cmd=WheelchairCommand.STOP, estop=False)

    def emergency_stop(self) -> None:
        self._current_command = WheelchairCommand.STOP
        if not self._closed:
            self._emit_frame(msg_type="CMD", cmd=WheelchairCommand.STOP, estop=True)

    def close(self) -> None:
        if not self._closed:
            self.emergency_stop()
            self._closed = True


class MockESP32SerialDevice:
    """In-memory mock ESP32 microcontroller endpoint verifying CRC, watchdog TTL, and E-STOP."""

    def __init__(self, *, default_ttl_ms: int = DEFAULT_TTL_MS) -> None:
        self.default_ttl_ms = int(default_ttl_ms)
        self.active_command: WheelchairCommand = WheelchairCommand.STOP
        self.estop_latched: bool = False
        self.last_rx_ms: Optional[int] = None
        self.last_seq: int = 0
        self.last_ttl_ms: int = int(default_ttl_ms)
        self.last_reason: str = "init_stop"
        self.sensors: ESP32SensorTelemetry = ESP32SensorTelemetry()
        self.accepted_frames: List[ESP32SerialFrame] = []
        self.rejected_lines: List[Tuple[str, str]] = []

    def update_sensors(self, sensors: ESP32SensorTelemetry) -> None:
        self.sensors = sensors
        blocked, reason = sensors.blocks_motion(self.active_command)
        if blocked:
            self.active_command = WheelchairCommand.STOP
            self.last_reason = reason

    def receive_wire_line(self, line: str, *, now_ms: Optional[int] = None) -> WheelchairCommand:
        ts_ms = int(time.monotonic() * 1000.0) if now_ms is None else int(now_ms)
        try:
            frame = ESP32SerialFrame.from_wire_line(line)
        except Exception as exc:
            self.rejected_lines.append((line, str(exc)))
            self.active_command = WheelchairCommand.STOP
            self.last_reason = f"rx_rejected:{exc}"
            return self.active_command

        if frame.seq <= self.last_seq:
            self.rejected_lines.append((line, f"duplicate_or_out_of_order_seq:{frame.seq}<={self.last_seq}"))
            self.active_command = WheelchairCommand.STOP
            self.last_reason = "duplicate_or_stale_seq"
            return self.active_command

        if (ts_ms - frame.ts_ms) > frame.ttl_ms:
            self.rejected_lines.append((line, f"stale_packet_age:{ts_ms - frame.ts_ms}ms>{frame.ttl_ms}ms"))
            self.active_command = WheelchairCommand.STOP
            self.last_reason = "stale_packet_rejected"
            return self.active_command

        self.last_seq = frame.seq
        self.accepted_frames.append(frame)
        self.last_rx_ms = ts_ms
        self.last_ttl_ms = frame.ttl_ms
        if frame.estop:
            self.estop_latched = True
            self.active_command = WheelchairCommand.STOP
            self.last_reason = "estop_latched"
            return self.active_command
        if self.estop_latched:
            self.active_command = WheelchairCommand.STOP
            self.last_reason = "estop_held"
            return self.active_command
        proposed = WheelchairCommand(frame.cmd)
        blocked, block_reason = self.sensors.blocks_motion(proposed)
        if blocked:
            self.active_command = WheelchairCommand.STOP
            self.last_reason = block_reason
            return self.active_command
        self.active_command = proposed
        self.last_reason = f"rx_{frame.msg_type.lower()}"
        return self.active_command

    def poll_watchdog(self, now_ms: int) -> WheelchairCommand:
        """Fail safe to STOP whenever time since last valid frame exceeds `ttl_ms`."""
        if self.last_rx_ms is None or (int(now_ms) - self.last_rx_ms) > self.last_ttl_ms:
            self.active_command = WheelchairCommand.STOP
            self.last_reason = "watchdog_ttl_expired"
        return self.active_command

    def reset_estop(self) -> WheelchairCommand:
        self.estop_latched = False
        self.active_command = WheelchairCommand.STOP
        self.last_reason = "estop_reset_stop"
        return self.active_command
