# P21 IoT, Messaging & Security Validation Report

**Scope:** Localhost/LAN HTTP `CaregiverDashboardServer`, SQLite state store, `PatientCommunicationController` sync, `ARGUS Watch` intake, and `ARGUS Link` MQTT security bridge.

---

## 1. HTTP / Caregiver Security & Lifecycle Matrix

| Test Vector | Mechanism Checked | Measured Result |
| :--- | :--- | :--- |
| **Unauthorized HTTP Access (`--lan`)** | `POST /api/requests` & `POST /api/watch` without valid bearer token/cookie | **Rejected (`HTTP 401`)** (`unauth_rejected: true`) |
| **Malformed JSON Payloads** | Corrupt/non-object JSON body on `POST /api/requests` | **Rejected (`HTTP 400`)** (`malformed_rejected: true`) |
| **Forbidden Remote Motor Endpoints** | Any request matching `/api/motor*` | **Unconditionally Blocked (`HTTP 403`, `actual_motor_command: STOP`)** |
| **Request Deduplication** | Repeat identical active `Help` within dedup window | **Blocked (`HTTP 409`, `duplicate_active_request`)** |
| **Care Lifecycle & Replies** | `Submit -> Ack -> Reply -> Resolve -> Assist /api/state Poll` | **`request_lifecycle: true`**, **`reply_delivered_to_assist: true`** (`"Someone is coming"`) |
| **Care Rest Eyes Resume (HTTP + Local)** | `POST /api/patient/resume_rest` (`rest_eyes_resume_seq` sync) | Patient UI exits Rest Eyes on next poll while gaze exit stays strictly blocked (`exit_rest_eyes(trigger="gaze") == False`) |
| **Multi-Session Dashboard Refresh** | Concurrent/repeated `GET /api/state` reads | Consistent request counts & active safety lock flags (`multi_session_state_consistent: true`) |
| **Network Interruption & Reconnect** | Offline request queuing -> Care server restoration -> auto-flush | **`offline_reconnect_sync: true`** (`0` remaining offline queue items) |
| **SQLite Restart Recovery** | Store reopened from disk (`LocalIoTStateStore(db_path=...)`) after `Help` urgent lock | **`sqlite_restart_lock_persisted: true`** (`mobility_locked == True` survived restart) |

---

## 2. ARGUS Link MQTT Bridge Security Matrix

Tested with `ArgusLinkMQTTBridge` + `MockMQTTTransport` (note: local host `.venv` lacks `paho-mqtt` and OS lacks `mosquitto` broker):

| MQTT Rule | Injected Fault | Measured Outcome |
| :--- | :--- | :--- |
| **Stale Command Rejection** | `timestamp_s = 1.0` (> `max_message_age_s`) | **Rejected** (`stale_timestamp_rejected`) |
| **Nested Forbidden Keys** | Nested `{"nested": {"bgr_frame": "x", "arm_mobility": True}}` | **Rejected** (`forbidden_control_or_biometric_keys`) |
| **Topic Prefix ACL Enforcement** | Message on `argus/other_p/reply` to `p1` bridge | **Rejected** (`unauthorized_topic_prefix`) |
| **Queue Overflow Boundedness** | `7` outbound publishes while disconnected (`max_queue_size=4`) | **Bounded cleanly at `4/4`** without crash |
| **Inbound Mobility Prohibition** | Messages on `argus/p1/chair` | Unconditionally rejected (`inbound_mobility_topic_forbidden`) |
