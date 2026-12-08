# ARGUS Link — MQTT Integration Guide (`docs/P15_MQTT_INTEGRATION_GUIDE.md`)

## 1. Purpose

`src/reach/mqtt_transport.py` provides the optional **ARGUS Link** MQTT foundation while keeping the validated local HTTP + SQLite API (`src/iot/protocol.py`, `src/iot/dashboard.py`) completely intact.

- **In-Process Mock Mode (`MockMQTTTransport`)**: Works offline with zero broker installation for CI tests, local simulation, reconnect recovery, and retained/stale rejection tests.
- **Optional Mosquitto Mode (`PahoMQTTTransport`)**: Ready for Raspberry Pi / Arch Linux LAN deployments when `paho-mqtt` and a local Mosquitto broker are configured.

---

## 2. Canonical Topic Hierarchy (`argus/p1/*`)

| Topic | Direction | Purpose | Notes |
|---|---|---|---|
| `argus/p1/request` | Assist -> Link | Structured patient communication intent (`Help`, `Water`, etc.) | Non-biometric JSON only |
| `argus/p1/safety` | Watch/Assist/Link -> Supervisor/Care | Typed safety alerts (`POSSIBLE_FALL`, `PAIN_REQUEST`, etc.) | Includes `simulated` & `confidence` |
| `argus/p1/chair` | Chair -> Care (Read-Only) | Read-only mobility simulation & E-STOP state | **Inbound commands on `/chair` strictly rejected** |
| `argus/p1/reply` | Care -> Assist/Supervisor | Caregiver `ack_request`, `ack_safety`, `resolve_safety`, `resume_rest_eyes` | Requires valid fresh envelope |
| `argus/p1/companion` | Supervisor/Care -> Companion | Expression cues, gentle announcements, reminders | Disabled physical ESP32 stubs |
| `argus/p1/device/status` | Node -> Care/Link | Connectivity, supervisor lock, health summary | Heartbeat metadata |

---

## 3. Envelope Schema & Freshness Rules (`argus_reach_v1`)

Every MQTT payload uses `MQTTEnvelope`:
- `schema_version`: `"argus_reach_v1"`
- `event_id`: Unique ID (`mq_<hex>`)
- `patient_id`, `device_id`, `topic`
- `timestamp_utc`, `timestamp_s` (epoch seconds)
- `retained`: boolean
- `payload`: dictionary (raw frames, landmarks, `motor_pwm`, `arm_mobility`, `reset_estop`, `wheelchair_command` are rejected)

### Security & Safety Enforcements
1. **Zero Mobility Authorization over MQTT**: `argus/p1/chair` rejects any inbound publish; control keys such as `arm_mobility`, `reset_estop`, `motor_pwm`, `wheelchair_command` are dropped and logged in `ArgusLinkMQTTBridge.rejected_log`.
2. **Retained & Stale Rejection**: Messages flagged `retained=true` or older than `max_message_age_s` (`30.0s` default) are rejected so replayed/stale broker messages cannot reset E-STOP, resolve alerts, or authorize movement.
3. **Deduplication & Bounded Queues**: `max_seen_ids=512` prevents duplicate delivery; `max_queue_size=64` buffers outbound alerts cleanly while offline and flushes on reconnect.
4. **No Hardcoded Secrets**: `MQTTBrokerConfig` reads `ARGUS_MQTT_USER` and `ARGUS_MQTT_PASSWORD` from environment variables and supports mTLS/CA certificates (`ca_cert_path`, `client_cert_path`, `client_key_path`).

---

## 4. Recommended Mosquitto ACL & LAN Deployment Checklist

When enabling Mosquitto on Raspberry Pi 4B:
```conf
# Example /etc/mosquitto/acl
user argus_chair
topic readwrite argus/p1/request
topic readwrite argus/p1/safety
topic write argus/p1/chair
topic write argus/p1/device/status
topic read argus/p1/reply

user argus_care
topic read argus/p1/#
topic write argus/p1/reply
```
Always enable TLS + per-user password file (`mosquitto_passwd`) before binding beyond `127.0.0.1`.
