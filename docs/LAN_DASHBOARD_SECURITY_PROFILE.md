# NRL_ARGUS — Optional Authenticated LAN Caregiver Dashboard Security Profile

> [!IMPORTANT]
> **Default Binding:** `CaregiverDashboardServer` binds **strictly to `127.0.0.1`** (`localhost` only) and raises `ValueError` on any non-loopback address (`0.0.0.0` or LAN IP). Never expose an unauthenticated server directly to a network.

---

## 1. Security & Privacy Invariants

1. **Zero Biometric or Image Exposure:** `/api/heartbeat` and `/api/state` reject any image, raw frame, facial landmark, hand landmark, or motor payload (`FORBIDDEN_TELEMETRY_KEYS`).
2. **Zero Remote Motor Control:** `/api/motor*` unconditionally returns `HTTP 403 {"error": "motor_control_disabled", "actual_motor_command": "STOP"}`.
3. **Caregiver Smartphone / Tablet Access Architecture:** Keep `CaregiverDashboardServer` bound to `127.0.0.1:8765`, and terminate TLS + strong authentication in front of it via an authenticated LAN reverse proxy (Caddy or Nginx) on the Raspberry Pi.

---

## 2. Example Authenticated Reverse Proxy Profile (Caddyfile, Optional Future LAN Use)

```caddyfile
# Place on Raspberry Pi 4B only on a trusted local WPA2/WPA3 LAN
https://argus-pi.local:8443 {
    tls internal
    basic_auth {
        caregiver <BCRYPT_HASH_GENERATED_ON_PI>
    }
    reverse_proxy 127.0.0.1:8765
}
```

Or restrict `POST /api/simulate` and allow only `GET /`, `GET /api/state`, `GET /api/health`, and `POST /api/requests/*/ack` behind HTTPS + Basic/Bearer authentication.
