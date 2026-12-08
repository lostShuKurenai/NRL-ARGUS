# P18 ARGUS Companion Event Validation Report

**Timestamp:** `2026-12-08T16:45+05:30`
**Suite:** `tests/test_p18_companion.py`

---

## 1. Verified Event & State Transitions

| Test Case | Verified Behavior |
| --- | --- |
| `test_companion_events_dedup_reminders_privacy_and_hw_disabled` | Event transitions (`REQUEST_CREATED`, `CAREGIVER_REPLY`, `REMINDER_DUE`, `URGENT_ALERT_CREATED`, `URGENT_ALERT_RESOLVED`, `DEVICE_OFFLINE`), event-ID duplicate speech suppression, privacy-mode speech block, `ESP32CompanionContract` returning `HARDWARE_DISABLED`, and all 10 expression canvases rendered cleanly |
| `test_store_snapshot_sync_does_not_replay_stale_requests` | Initial snapshot sync baselines prior `Water` request without duplicate announcement; subsequent `Food` request triggers `REQUEST_RECEIVED` |
| `test_multi_camera_fusion_never_suppresses_single_camera_urgent_event` | `POSSIBLE_FALL` on secondary `companion_camera` passes through immediately even when `room_camera` reports `NONE` |
| `test_run_companion_headless_demo_cli` | `scripts/run_companion.py --demo --headless --max-frames 2` exited `0` with `can_control_mobility: false` and `hardware_enabled: false` |
