# P19 ESP32 Protocol Validation Report

**Timestamp:** `2026-12-08T16:55+05:30`
**Module:** `src/hardware/esp32_protocol.py`

---

## 1. Protocol & Safety Contract (`nrl_argus_uart_v1`)

- **Physical Actuation Guard:** `SerialESP32MotorDriver(hardware_enabled=True)` raises `PermissionError`; all `send_command` calls emit `STOP` frames only while physical motors remain disabled.
- **CRC-16 Integrity:** Every frame encodes canonical sorted JSON + `crc16`; corrupted frames are rejected to `STOP`.
- **Sequence & Freshness Validation:** `MockESP32SerialDevice` rejects duplicate or out-of-order `seq <= last_seq` (`duplicate_or_stale_seq`) and expired packets `(now_ms - ts_ms) > ttl_ms` (`stale_packet_rejected`), enforcing `STOP`.
- **Watchdog Timeout:** `DEFAULT_TTL_MS = 250 ms` (`MAX_TTL_MS = 500 ms`); exceeding `ttl_ms` without a fresh packet transitions `poll_watchdog()` to `STOP` (`watchdog_ttl_expired`). (More conservative than the brief's `300 ms` watchdog proposal; preserved without weakening.)
- **Sensor Telemetry Safety Override (`ESP32SensorTelemetry`):** Simulated front/rear obstacle `< 45.0 cm`, front/rear drop detection, or unhealthy sensor status overrides motion commands immediately to `STOP`.
- **Verified Tests:** `tests/test_p19_link_and_edge.py` + `tests/test_p13_1_hw_iot_and_quant.py` + `tests/test_simulator_iot_and_esp32.py`.
