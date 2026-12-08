# P15 ARGUS Care V3 Validation Report

**Timestamp:** `2026-12-08T16:05+05:30`
**Scope:** ARGUS Care V3 (`src/iot/dashboard.py`, `src/iot/protocol.py`, `src/reach/supervisor.py`)

---

## 1. Dashboard V3 Capabilities Verified

1. **Latest Request, Quick Replies & Resolution Lifecycle**:
   - `POST /api/requests/<id>/ack`: single-ack enforcement (`409 Conflict` on duplicate retry).
   - `POST /api/requests/<id>/resolve`: transitions request to `RESOLVED` and persists in SQLite (`caregiver_requests`).
   - `POST /api/requests/<id>/reply` & `POST /api/patient/reply`: supports presets (`Someone is coming`, `Please wait`, `Request received`, `Assistance provided`) and custom replies delivered to Assist UI & spoken once.
2. **Urgent Safety Alerts & Mobility Lock Integration**:
   - `Help` and `Pain` requests escalate into `SafetyEventSupervisor` (`HELP_REQUEST`, `PAIN_REQUEST`), locking simulated mobility.
   - `POST /api/safety/<id>/ack` keeps mobility locked; `POST /api/safety/<id>/resolve` clears safety lock only when no unresolved urgent events remain and leaves mobility `DISARMED`.
   - Unresolved locks survive history pressure (`105` resolved warnings) and SQLite database reload across restart.
3. **Telemetry, Health, Companion & Reminders**:
   - Dashboard displays `communication_mode` (`layout_mode`, `rest_eyes_mode`), `camera_health`, `companion_status`, `reminders` (`POST /api/reminders`), read-only mobility/hand telemetry, and medical disclaimer (`Not medical advice`).
4. **Security & Motor Isolation**:
   - LAN mode enforces Bearer token / HttpOnly cookie authentication (`401` when unauthorized), HTML escaping (`escapeHtml`), forbidden key rejection, and `POST /api/motor*` returns `403 Forbidden` with `"actual_motor_command": "STOP"`.
   - `node --check` passed cleanly on extracted `DASHBOARD_HTML` JavaScript.

## 2. Automated Test Coverage

- `test_caregiver_v3_replies_resolution_reconnection_and_multi_session` (loopback HTTP + SQLite): verified multi-client `/api/state`, caregiver reply delivery and single-speech dedup, `409` duplicate ack block, `RESOLVED` persistence across reload, and reminder configuration.
- `test_manual_dwell_and_authenticated_care_ack_without_camera_or_socket`: verified LAN auth rejection (`401`), ack (`200`), experimental control gating (`404` when `--intel-demo` / `enable_experimental_controls=False`), and motor block (`403`).
- `test_acknowledged_lock_survives_history_pressure_and_restart`: verified persistent safety lock across restart.

## 3. Limitations & Manual Verification Pending

- Foreground Web Audio chimes (`Alert: Emergency Only` / `All Requests` / `OFF`) and mobile browser reconnect on a physical smartphone over LAN remain pending physical phone testing. Locked/backgrounded phone OS audio playback is not claimed.
