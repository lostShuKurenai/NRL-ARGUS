# P18 ARGUS Companion Implementation Report

**Timestamp:** `2026-12-08T16:45+05:30`
**Modules:** `src/reach/companion.py`, `scripts/run_companion.py`

---

## 1. Virtual Companion Implementation

- **Expressive State Machine (`CompanionExpression`):** `IDLE`, `LISTENING`, `REQUEST_RECEIVED`, `SPEAKING`, `CAREGIVER_REPLY_RECEIVED`, `REMINDER`, `ALERT`, `OFFLINE`, `PRIVACY_MODE`, and `RESTING`.
- **Lightweight Visual Interface (`render_companion_window` & `render_companion_badge`):** Pure CPU OpenCV rendering at `800x480` (compatible with desktop, small HDMI, and future TFT/OLED layouts) without GPU overhead.
- **Event Integration (`handle_event`, `sync_from_store_snapshot`):** Subscribes to typed `ReachEvent` payloads (`REQUEST_CREATED`, `REQUEST_ACKNOWLEDGED`, `CAREGIVER_REPLY`, `REMINDER_DUE`, `URGENT_ALERT_CREATED`, `URGENT_ALERT_RESOLVED`, `DEVICE_OFFLINE`) and `LocalIoTStateStore` snapshots, baselines existing requests on connect so stale history is not replayed, and deduplicates announcements via `_seen_event_ids`.
- **Reminders & Privacy Mode:** Supports water, medicine, and check-in reminders (explicitly schedule cues only — never recommends or modifies prescribed dosages). Privacy mode pauses speech and displays closed-eye sleep canvas.
- **Safety Boundaries:** `can_control_mobility = False`; `ESP32CompanionContract.physical_hardware_enabled = False` (returns `HARDWARE_DISABLED`).
- **Multi-Camera Watch Fusion (`MultiCameraWatchFusion`):** Merges primary room/chair camera and companion camera observations while ensuring any single-camera urgent cue immediately alerts the caregiver without cross-camera suppression.
