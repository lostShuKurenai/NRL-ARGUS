# P15 ARGUS Assist Implementation Report

**Timestamp:** `2026-12-08T16:05+05:30`
**Scope:** ARGUS Assist V3 (`src/iot/patient_ui.py`, `src/iot/ui_assets.py`, `src/iot/protocol.py`, `src/reach/speech.py`, `src/runtime/unified_ui.py`)

---

## 1. Canonical 9-Request Schema & Alias Mapping

- Implemented `CANONICAL_REQUEST_SCHEMA`, `REQUEST_ALIAS_MAP`, and `resolve_canonical_request_type()` in `src/iot/protocol.py`.
- All 9 required communication intents are supported natively: `Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`.
- Backward-compatible P14.1 aliases are preserved (`Meal`->`Food`, `Washroom`->`Toilet`, `Assistance`/`Emergency help`->`Help`, `Medicine request`->`Medicine`, `Repositioning`->`Repositioning`), while `SUPPORTED_CAREGIVER_REQUESTS` keeps the 8-item P14.1 contract intact and `EXTENDED_CAREGIVER_REQUESTS` exposes all 15 forms.
- Cross-alias duplicate prevention checks `canonical_type` so submitting `"Meal"` while `"Food"` is pending (or vice versa) is rejected cleanly as `"duplicate_active_request"`.
- Every `CaregiverRequestRecord` stores `request_id`, `canonical_type`, `patient_id`, `device_id`, `label_en`, `label_hi`, `timestamp_utc`, `priority`, `source`, `delivery_state`, `acknowledgement_state`, `resolution_state`, `caregiver_reply`, and `resolved_by`/`resolved_utc`, persisted across restarts via automatic SQLite schema migration.

## 2. Accessible Patient UI & Navigation

- **Layouts preserved & extended**: `focus4`, `horizontal2`, `diagnostic`, `legacy`, plus `paginated9` (3 large tiles/page + dwell-accessible `Next Page` + `Rest Eyes`) and calibration-gated `grid9`.
- **Dwell & Look-Away Controls**: Presets `(1.0s, 1.5s, 2.5s)`, immediate dwell clear on out-of-bounds/off-tile look-away, `BLINK_HOLD` pause, `TRACKING_LOST` cancellation, and `0.60s` post-trigger cooldown.
- **Rest Eyes Mode**: `[Z]` or dwell `Rest Eyes` tile clears dwell and pending confirmation, blocks gaze selection, refuses `trigger="gaze"` exit, and resumes only via `[Z]`, `Space`, or Caregiver `/api/patient/resume_rest`.
- **Indicators & Replies**: Displays input mode (`GAZE`/`MOUSE`), tracking state, tracking confidence percentage, calibration quality, and incoming caregiver replies (`Reply: ...`) without double-speaking.

## 3. Bilingual Offline Voice (`src/reach/speech.py`)

- Verified local `/usr/bin/espeak-ng` (with Hindi `hi` support) and `/usr/bin/espeak` availability.
- `SpeechQueueService` provides bounded non-blocking worker-thread playback, EN/HI switching, mute, volume scaling, `speak_request`, `speak_caregiver_ack`, `speak_caregiver_reply`, `speak_urgent_alert`, `speak_reminder`, and event-ID deduplication (`_seen_event_ids`).

## 4. Verification Summary

- `tests.test_p15_reach_suite` (`8/8` passed), `tests.test_p7_live_ui_and_argus_care`, `tests.test_p11_platform_suite`, `tests.test_integration_and_patient_ui`, and `tests.test_simulator_iot_and_esp32` (`33/33` passed in `9.757s`).
- Live webcam gaze usability across `paginated9` and audible speaker playback remain pending live operator testing.
