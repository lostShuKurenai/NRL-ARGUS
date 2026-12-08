# Security Policy — NRL_ARGUS (`v0.1.0-alpha`)

> [!WARNING]
> **Network Exposure Warning:** NRL_ARGUS is an experimental assistive prototype designed **strictly for trusted, private local-area networks (WPA2/WPA3 Wi-Fi) or loopback (`127.0.0.1`) operation**. Never expose `ARGUS Care` (`scripts/run_dashboard.py`) or MQTT brokers directly to the public internet without an authenticated TLS reverse proxy and firewall rules.

---

## 1. Safety & Hardware Boundaries

- **Physical Motor Output Remains `STOP`:** Production releases keep `DryRunMotorDriver` and `SerialESP32MotorDriver(hardware_enabled=False)`. No firmware flashing, actuator energization, automatic arming, or unsupervised mobility operation is authorized.
- **No Remote Motor Control:** `CaregiverDashboardServer` unconditionally blocks remote mobility endpoints (`/api/motor*` returns `HTTP 403 {"error": "motor_control_disabled", "actual_motor_command": "STOP"}`).
- **Gaze Isolation:** Eye gaze controls patient communication (`ARGUS Assist`) and calibration UIs only — gaze cannot authorize mobility by default.
- **Experimental Watch Non-Diagnostic:** `ARGUS Watch` cue monitoring emits clearly labelled `LIVE` / `RECORDED` / `SIMULATED` telemetry events and does **not** perform clinical diagnosis.

---

## 2. Local Network & Caregiver Dashboard Authentication

- **Loopback Default:** By default (`127.0.0.1:8765`), `CaregiverDashboardServer` accepts local loopback requests only and rejects unconfigured non-loopback bindings.
- **LAN Mode (`--lan`):** Passing `--lan` activates `LANSafetyAuth` (`src/iot/lan_security.py`) requiring bearer tokens or HMAC-signed session cookies (`POST /login` -> HTTP-only session cookie).
- **QR Code Hygiene:** Smartphone QR terminal printouts contain the LAN URL **only** — bearer tokens are never embedded inside QR codes, bash history (`--prompt-auth-token`), screenshots, or committed logs.
- **TLS / HTTPS Options:**
  - Native HTTPS: pass `--tls-cert <cert.pem> --tls-key <key.pem>` to `scripts/run_argus.py` or `scripts/run_dashboard.py`.
  - Reverse Proxy (Recommended on Raspberry Pi LAN): keep `ARGUS Care` on `127.0.0.1:8765` behind an internal-TLS reverse proxy (`docs/LAN_DASHBOARD_SECURITY_PROFILE.md`).

---

## 3. MQTT Access Control (`ARGUS Link`)

- `ArgusLinkMQTTBridge` (`src/reach/mqtt_transport.py`) enforces:
  - Per-patient topic-prefix ACLs (`argus/<patient_id>/*`), rejecting cross-patient wildcard topics (`#`, `+`).
  - Explicit message expiry (`expires_at_s`), sequence numbers (`sequence_number`), replay deduplication, and bounded internal queues.
  - Recursive nested key filtering (`find_forbidden_keys_recursive`) blocking biometric images, landmarks, or unauthorized motor commands over MQTT.
  - **No Default Public Broker:** Public/cloud MQTT brokers are prohibited; passwords load only from `ARGUS_MQTT_PASSWORD` environment variables (never hardcoded).

---

## 4. Privacy & Data Retention

- **Zero Biometric Streaming:** Webcam RGB frames, MediaPipe face/iris/hand landmarks, and raw video never leave the local compute host over HTTP (`/api/state`, `/api/heartbeat`, `/api/watch`) or MQTT.
- **Local-Only Persistence:** Caregiver request histories reside in local SQLite (`reports/caregiver_requests.db` or `--db-path`), excluded from Git via `.gitignore`.
- **Personalized Profiles:** Screen calibration registries (`models/gaze/registry/`) remain excluded from public source distributions.

---

## 5. Secrets Hygiene & Vulnerability Reporting

- Never commit `.env`, `*.pem`, `*.key`, token files, screenshots containing session credentials, or `reports/caregiver_requests.db`.
- To report a security issue privately before public disclosure, open a private GitHub Security Advisory on the repository or contact the repository maintainer directly (do not post live tokens, participant data, or exploit details in public issues).
