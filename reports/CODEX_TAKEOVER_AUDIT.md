# Codex takeover audit

The P15 implementation was already present in the working tree. The interrupted archive was opened read-only for inventory and integrity comparison. Its recorded path is `/home/dipesh/Documents/Dipesh/NRL_Backups/ARGUS_P15_INTERRUPTED_20261208_105447.tar.gz`. The project directory has no usable Git work tree. The standalone Reach project brief was absent from `docs/requirements/`, so the supplied requirements and Reach traceability matrix define the working scope.

The existing desktop environment provides OpenCV, MediaPipe, CPU PyTorch and ONNX Runtime. Optional QR and Paho packages are absent. The local eSpeak NG Hindi voice is listed. Audible speech remains a device check.

| Scope | Recovery finding |
| --- | --- |
| `events.py`, `supervisor.py`, Reach exports | Schemas, health and alert lifecycle exist. Fixed history eviction and restart loading so an unresolved alert remains locked. Synthetic lifecycle tests pass. |
| `speech.py`, `patient_ui.py`, `ui_assets.py` | Queue, EN/HI strings, nine-option layouts, Rest Eyes and pictogram resolution are present. Fixed legacy Focus4 and Horizontal2 confirmation mapping and kept both experimental layouts explicit. Bilingual device audio and nine-option gaze usability require rehearsal. |
| `app_state.py`, `unified_ui.py`, `run_argus.py` | Mode isolation, shared supervisor and Care telemetry are integrated. Fixed explicit manual dwell during camera loss, made input mode visible, and isolated live demo controls. |
| `dashboard.py`, `protocol.py` | Request storage, auth, notification preference, and urgent acknowledge/resolve paths exist. Fixed redundant polling, escaped rendered request and alert fields, and closed SQLite connections after transactions. Network integration requires verification outside the sandbox. |
| `mqtt_transport.py` | Mock transport and optional Paho adapter are present. Live runtime wiring, reconnect/freshness behavior and broker ACLs need integration validation. Payload checks currently inspect top-level keys and need nested-schema coverage before integration. |
| `watch.py`, `companion.py` | Watch replay, camera-health cues and unavailable pose backend exist. The virtual companion model and disabled ESP32 contract exist. Neither is a live demo service. |
| P15 and P16 configs | Reach profiles are deployment proposals that require runtime wiring and ARM64 checks. The P16 gesture proposal remains plan-only and the Hand V2 vocabulary remains active. |

The interrupted baseline run exposed two Assist regressions and seven socket-restricted checks. Some subprocesses in that run also crossed an intermediate edit, making their initial failures unsuitable as baseline evidence. The clean rerun isolated the remaining seven cases to TCP socket creation. See [Intel test results](INTEL_DEMO_TEST_RESULTS.md).

The validated Hand V2 and DS-CNN ONNX hashes match their historical identifiers. The workspace's gaze model registry and original 1200×900 DS-CNN calibration match the archive byte-for-byte. During the session a separate 1200×800 profile appeared and the legacy DS-CNN screen profile differed from the archive. Their provenance was not established and the takeover leaves those files as found. Use a fresh calibration for the actual operator and camera geometry.

## P15 open work

- Verify nine-intent pagination, confirmation parity and the stricter Grid9 calibration gate.
- Exercise EN/HI queue ordering, voice availability, mute and device audio. Verify Rest Eyes entry, look-away and deliberate local or caregiver resume.
- Validate alert timing, urgent UI, distinct acknowledgement and resolution, SQLite replay and shared safety behavior under concurrent load. Run the planned 30-minute session and measure end-to-end alert latency.
- Harden MQTT envelope validation and test broker authentication, ACLs, retained/stale rejection, reconnect and deduplication before integration.
- Validate the simulated Watch replay labels and obstruction/offline cues. Keep pose recognition experimental. Test virtual Companion state and reminders with hardware disabled.
- Wire and test desktop, single-device Pi and distributed Pi profiles.

P15 remains open. P16 requires P15 validation and user approval.
