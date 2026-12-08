# ARGUS Care — Caregiver Dashboard V3 & Mobile PWA Guide

## Overview
**ARGUS Care V3** (`src/iot/dashboard.py`, `src/iot/protocol.py`) runs an offline-first localhost or authenticated LAN caregiver web server with mobile PWA manifest, SQLite persistence, urgent alert lifecycle controls, and caregiver replies back to the patient UI.

## Launching ARGUS Care
```bash
# Via unified launcher (localhost-only by default)
.venv/bin/python scripts/argus_launcher.py care

# Or authenticated LAN pairing for smartphone browser over local Wi-Fi
.venv/bin/python scripts/run_dashboard.py --lan --prompt-auth-token
```

## V3 Features & Endpoints
1. **Latest Request & Caregiver Quick Replies**:
   - Displays latest patient request, English/Hindi labels, source, timestamp, delivery state, acknowledgement state, and resolution state.
   - Quick reply presets (`Someone is coming`, `Please wait`, `Request received`, `Assistance provided`) and custom reply input via `POST /api/requests/<id>/reply` and `POST /api/patient/reply`, delivered back to ARGUS Assist display and speech queue.
2. **Urgent Safety Alerts vs Routine Requests**:
   - `Help` and `Pain` escalate automatically into `SafetyEventSupervisor` (`HELP_REQUEST`, `PAIN_REQUEST`), locking simulated mobility until explicitly resolved.
   - Separate **Acknowledge** (`POST /api/safety/<id>/ack`) and **Resolve** (`POST /api/safety/<id>/resolve`), live elapsed timer, configurable 30s escalation status, and medical disclaimer (`Not medical advice`).
3. **Request Acknowledgement & Resolution**:
   - `POST /api/requests/<id>/ack` (rejects duplicate acknowledgement with `409 Conflict`).
   - `POST /api/requests/<id>/resolve` transitions request to `RESOLVED` and persists in SQLite across browser refreshes and server restarts.
4. **Telemetry, Health, Companion & Reminders**:
   - Displays read-only Hand/Mobility simulation telemetry, App Mode, Camera Health, Companion expression status, and Reminder settings (`POST /api/reminders`, schedule cues only with zero dosage advice).
   - Search, status (`PENDING`, `ACKNOWLEDGED`, `RESOLVED`), date filters (`GET /api/requests`), response analytics (`GET /api/analytics`), and CSV export (`GET /api/requests.csv`).
5. **Foreground Audio Alerts**:
   - Dropdown allows `Sound: OFF`, `Alert: Emergency Only`, or `Sound: All Requests`. Note: browser Web Audio alerts operate reliably while the caregiver tab is active in foreground; locked/backgrounded phone OS delivery is not claimed.

## Security & Motor Isolation
- LAN access requires authentication token / HttpOnly session cookie, escapes rendered fields, and rejects forbidden image/landmark/motor keys.
- `POST /api/motor` is unconditionally blocked with `HTTP 403 Forbidden` and `"actual_motor_command": "STOP"`.
