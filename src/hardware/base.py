"""Abstract motor driver interface with software-only dry-run implementation."""

from abc import ABC, abstractmethod
import logging
from typing import List

from src.control.commands import CommandPacket, WheelchairCommand

logger = logging.getLogger(__name__)


class MotorDriver(ABC):
    """Abstract interface for wheelchair motor actuation (ESP32 in future phase)."""

    @abstractmethod
    def send_command(self, packet: CommandPacket) -> bool:
        """Dispatch a vetted CommandPacket to the motor controller."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt all motors."""

    @abstractmethod
    def close(self) -> None:
        """Safely halt motors and release communication resources."""


class DryRunMotorDriver(MotorDriver):
    """Software-only motor sink for safe testing without physical hardware."""

    def __init__(self) -> None:
        self.current_command: WheelchairCommand = WheelchairCommand.STOP
        self.history: List[CommandPacket] = []
        self.closed: bool = False

    def send_command(self, packet: CommandPacket) -> bool:
        if self.closed:
            return False
        self.current_command = packet.command
        self.history.append(packet)
        logger.info(
            "[DRY-RUN MOTOR] cmd=%s estop=%s conf=%.2f reason=%s",
            packet.command.value,
            packet.emergency_stop,
            packet.confidence,
            packet.reason,
        )
        return True

    def emergency_stop(self) -> None:
        self.current_command = WheelchairCommand.STOP
        logger.warning("[DRY-RUN MOTOR] EMERGENCY STOP engaged -> STOP")

    def close(self) -> None:
        self.emergency_stop()
        self.closed = True
