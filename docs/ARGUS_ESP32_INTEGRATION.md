# ARGUS ESP32 Integration Specification (`nrl_argus_uart_v1`)

**Status:** Software protocol contract & mock device verified (`src/hardware/esp32_protocol.py`); physical motors strictly disabled (`hardware_enabled=False`).

## Wire Frame Contract
- JSON line over UART (`115200` baud) with `proto="nrl_argus_uart_v1"`, `type` (`CMD` | `HEARTBEAT`), `seq`, `ts_ms`, `ttl_ms` (`250 ms` default, `500 ms` max), `cmd`, `estop`, and `crc16`.
- `MockESP32SerialDevice` enforces CRC-16 validation, strict monotonic `seq` (rejects duplicates/out-of-order), freshness `(now_ms - ts_ms) <= ttl_ms`, watchdog timeout expiry (`poll_watchdog()`), latched E-STOP, and `ESP32SensorTelemetry` obstacle (`< 45 cm`) / drop / sensor-health `STOP` overrides.

## Proposed Hardware Prerequisites (Do Not Wire Before Spec Verification)
- Motor driver pin mappings must NOT be finalized until exact motor driver board, stall current, and encoder/optocoupler specs are confirmed.
- Independent physical emergency stop mushroom switch interrupting motor power directly (independent of software and ESP32).
- Ultrasonic/ToF front & rear obstacle sensors + downward drop sensors.
