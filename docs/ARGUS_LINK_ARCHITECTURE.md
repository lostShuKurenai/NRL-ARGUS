# ARGUS Link Architecture (`docs/ARGUS_LINK_ARCHITECTURE.md`)

## Transport Abstraction
- **Local HTTP + SQLite (`src/iot/dashboard.py`, `src/iot/protocol.py`):** Preserved as primary caregiver LAN dashboard & persistent store.
- **Additive MQTT Bridge (`src/reach/mqtt_transport.py`):** Supports `MockMQTTTransport` (in-process offline testing) and optional `PahoMQTTTransport` (local Mosquitto broker).
- **Schema (`argus_reach_v1`):** Versioned `MQTTEnvelope` with `event_id`, `patient_id`, `device_id`, `topic`, `timestamp_utc`, `timestamp_s`, `sequence_number`, `expires_at_s`, `retained`, and `payload`.

## Topics & Security Rules
- `argus/<pid>/request`: Assist -> Link patient requests (non-biometric JSON only).
- `argus/<pid>/safety`: Watch/Assist -> Supervisor/Care alerts (`simulated`, `confidence`).
- `argus/<pid>/chair`: Read-only telemetry (`inbound_mobility_topic_forbidden`).
- `argus/<pid>/reply`: Care -> Assist/Supervisor (`ack_request`, `ack_safety`, `resolve_safety`, `resume_rest_eyes`).
- `argus/<pid>/companion`: Supervisor/Care -> Companion expressions & reminders.
- `argus/<pid>/device/status`: Node heartbeat & safety lock summary.

All nested payloads are scanned recursively for forbidden biometric/motor keys (`find_forbidden_keys_recursive`), retained & expired messages are rejected, and credentials (`ARGUS_MQTT_USER`, `ARGUS_MQTT_PASSWORD`) + TLS paths are never hardcoded.
