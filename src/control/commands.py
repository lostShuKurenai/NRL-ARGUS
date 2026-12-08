"""Command representation and fail-safe state enforcement for wheelchair control."""

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any, Optional


class WheelchairCommand(str, Enum):
    """Canonical movement commands; STOP is always the safe default."""

    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STOP = "STOP"


VALID_COMMANDS = frozenset(WheelchairCommand)


def is_valid_confidence(confidence: Any) -> bool:
    """Return True if confidence is a finite number within [0.0, 1.0]."""
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return False
    return math.isfinite(confidence) and 0.0 <= float(confidence) <= 1.0


def parse_command(raw_command: Any) -> WheelchairCommand:
    """Validate and convert a raw value into a WheelchairCommand, or raise ValueError."""
    if isinstance(raw_command, WheelchairCommand):
        return raw_command
    if isinstance(raw_command, str):
        normalized = raw_command.strip().upper()
        try:
            return WheelchairCommand(normalized)
        except ValueError as exc:
            raise ValueError(f"Unsupported wheelchair command: {raw_command!r}") from exc
    raise ValueError(f"Invalid command type: {type(raw_command).__name__}")


@dataclass(frozen=True)
class CommandPacket:
    """Timestamped command payload emitted by fusion and vetted by SafetyController."""

    command: WheelchairCommand = WheelchairCommand.STOP
    reason: str = "default_stop"
    confidence: float = 0.0
    timestamp_s: float = field(default_factory=time.monotonic)
    emergency_stop: bool = False
    source: str = "safety_default"

    @property
    def is_movement(self) -> bool:
        """Return True only when this packet requests physical motion."""
        return self.command != WheelchairCommand.STOP


@dataclass(frozen=True)
class SafetyConfig:
    """Fail-safe thresholds governing command expiration and confidence gating."""

    command_timeout_s: float = 0.5
    max_frame_age_s: float = 0.5
    min_confidence: float = 0.70


class SafetyController:
    """Final safety gate enforcing STOP-by-default, E-STOP latching, and timeouts."""

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self._emergency_stop_active = False
        self._last_packet = self._make_stop_packet(
            reason="initial_default_stop",
            now_s=time.monotonic(),
        )
        self._last_valid_timestamp_s = self._last_packet.timestamp_s

    @property
    def emergency_stop_active(self) -> bool:
        """Return True while an emergency-stop latch is engaged."""
        return self._emergency_stop_active

    @property
    def current_command(self) -> WheelchairCommand:
        """Return the currently active safe wheelchair command."""
        return self._last_packet.command

    @property
    def last_packet(self) -> CommandPacket:
        """Return the most recent vetted command packet."""
        return self._last_packet

    def _make_stop_packet(
        self,
        reason: str,
        now_s: float,
        emergency_stop: bool = False,
        source: str = "safety_controller",
    ) -> CommandPacket:
        return CommandPacket(
            command=WheelchairCommand.STOP,
            reason=reason,
            confidence=1.0 if emergency_stop else 0.0,
            timestamp_s=now_s,
            emergency_stop=emergency_stop,
            source=source,
        )

    def trigger_emergency_stop(
        self,
        reason: str = "manual_emergency_stop",
        now_s: Optional[float] = None,
    ) -> CommandPacket:
        """Latch emergency STOP, overriding all movement until explicitly reset."""
        ts = time.monotonic() if now_s is None else now_s
        self._emergency_stop_active = True
        self._last_packet = self._make_stop_packet(
            reason=reason,
            now_s=ts,
            emergency_stop=True,
        )
        self._last_valid_timestamp_s = ts
        return self._last_packet

    def reset_emergency_stop(self, now_s: Optional[float] = None) -> CommandPacket:
        """Clear the emergency-stop latch while keeping the wheelchair in STOP."""
        ts = time.monotonic() if now_s is None else now_s
        self._emergency_stop_active = False
        self._last_packet = self._make_stop_packet(
            reason="emergency_stop_reset",
            now_s=ts,
            emergency_stop=False,
        )
        self._last_valid_timestamp_s = ts
        return self._last_packet

    def evaluate(
        self,
        packet: Optional[CommandPacket],
        *,
        camera_ok: bool = True,
        now_s: Optional[float] = None,
    ) -> CommandPacket:
        """Validate a candidate CommandPacket against all safety invariants."""
        ts = time.monotonic() if now_s is None else now_s

        if self._emergency_stop_active:
            self._last_packet = self._make_stop_packet(
                reason="emergency_stop_active",
                now_s=ts,
                emergency_stop=True,
            )
            return self._last_packet

        if not camera_ok:
            self._last_packet = self._make_stop_packet(reason="camera_failure", now_s=ts)
            return self._last_packet

        if packet is None:
            self._last_packet = self._make_stop_packet(reason="missing_command", now_s=ts)
            return self._last_packet

        try:
            validated_cmd = parse_command(packet.command)
        except ValueError:
            self._last_packet = self._make_stop_packet(reason="invalid_command", now_s=ts)
            return self._last_packet

        if packet.emergency_stop:
            return self.trigger_emergency_stop(
                reason=packet.reason or "emergency_stop_triggered",
                now_s=ts,
            )

        if (
            not isinstance(packet.timestamp_s, (int, float))
            or isinstance(packet.timestamp_s, bool)
            or not math.isfinite(packet.timestamp_s)
            or packet.timestamp_s < 0
        ):
            self._last_packet = self._make_stop_packet(reason="invalid_timestamp", now_s=ts)
            return self._last_packet

        if (ts - packet.timestamp_s) > self.config.command_timeout_s:
            self._last_packet = self._make_stop_packet(reason="command_expired", now_s=ts)
            return self._last_packet

        if validated_cmd != WheelchairCommand.STOP:
            if (
                not is_valid_confidence(packet.confidence)
                or float(packet.confidence) < self.config.min_confidence
            ):
                self._last_packet = self._make_stop_packet(
                    reason="low_or_invalid_confidence",
                    now_s=ts,
                )
                return self._last_packet

        safe_packet = CommandPacket(
            command=validated_cmd,
            reason=packet.reason,
            confidence=float(packet.confidence) if is_valid_confidence(packet.confidence) else 0.0,
            timestamp_s=float(packet.timestamp_s),
            emergency_stop=False,
            source=packet.source,
        )
        self._last_packet = safe_packet
        self._last_valid_timestamp_s = ts
        return self._last_packet

    def check_timeout(self, now_s: Optional[float] = None) -> CommandPacket:
        """Expire any active movement command once its timeout window elapses."""
        ts = time.monotonic() if now_s is None else now_s
        if self._emergency_stop_active:
            return self._last_packet

        if (
            self._last_packet.command != WheelchairCommand.STOP
            and (ts - self._last_valid_timestamp_s) > self.config.command_timeout_s
        ):
            self._last_packet = self._make_stop_packet(reason="command_expired", now_s=ts)
        return self._last_packet
