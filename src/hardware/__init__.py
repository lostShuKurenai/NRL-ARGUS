"""Hardware motor driver abstraction and dry-run simulation sink."""

from .base import DryRunMotorDriver, MotorDriver
from .esp32_protocol import (
    DEFAULT_TTL_MS,
    MAX_TTL_MS,
    PROTOCOL_VERSION,
    ESP32SerialFrame,
    MockESP32SerialDevice,
    SerialESP32MotorDriver,
    compute_crc16_hex,
)

__all__ = [
    "DEFAULT_TTL_MS",
    "DryRunMotorDriver",
    "ESP32SerialFrame",
    "MAX_TTL_MS",
    "MockESP32SerialDevice",
    "MotorDriver",
    "PROTOCOL_VERSION",
    "SerialESP32MotorDriver",
    "compute_crc16_hex",
]