# ARGUS Reach Core Architecture (`docs/ARGUS_REACH_ARCHITECTURE.md`)

> **Requirements Brief Note**: Checked `docs/requirements/` prior to P15 implementation. `docs/requirements/Argus-Reach-Project-Brief.md` and `docs/requirements/Argus-Reach-Project-Brief.pdf` are **absent** in the workspace, so this architecture aligns directly with the explicit P15 requirements and preserves the verified P14.1 baseline (`171/171` tests passing, personalized combined screen RMSE `0.1170`, `gazenet_ds_cnn_onnx`, Hand V2, physical motor output strictly `STOP`).

---

## 1. Subsystem Decomposition

ARGUS Reach preserves existing `src/vision/`, `src/calibration/`, `src/fusion/`, `src/sim/`, `src/iot/`, and `src/runtime/` modules while organizing system responsibilities into six cleanly decoupled modules connected through typed events (`src/reach/events.py`):

```
                    +-------------------------------------+
                    |     Shared Safety Event Supervisor   |
                    |  (src/reach/supervisor.py)          |
                    |  NORMAL -> ALERT_ACTIVE             |
                    |         -> ACKNOWLEDGED -> RESOLVED    |
                    |  Urgent lock on Mobility + E-STOP    |
                    +------------------+------------------+
                                       |
      +----------------+---------------+---------------+----------------+
      |                |                               |                |
      v                v                               v                v
+-----------+    +------------+                 +------------+    +-------------+
| ARGUS     |    | ARGUS      |                 | ARGUS      |    | ARGUS       |
| Assist V3 |    | Drive      |                 | Watch      |    | Companion   |
| Patient   |    | Simulated  |                 | Room/Pose  |    | Virtual UI  |
| Comms &   |    | Mobility & |                 | Monitoring |    | & Future    |
| Voice TTS |    | Dry-Run    |                 | Interface  |    | ESP32 Stub  |
+-----+-----+    +------------+                 +-----+------+    +------+------+
      |                                               |                  |
      +-----------------------+-----------------------+------------------+
                              |
                              v
                    +------------------+
                    | ARGUS Link       |
                    | HTTP + SQLite &  |
                    | MQTT Transport   |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    | ARGUS Care V2    |
                    | Caregiver Mobile |
                    | / Web Dashboard  |
                    +------------------+
```

### Module Contracts

1. **ARGUS Assist (`src/iot/patient_ui.py`, `src/iot/ui_assets.py`, `src/reach/speech.py`)**
   - Patient communication across 9 primary intents (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`) plus backward-compatible P14 aliases (`Meal`, `Washroom`, `Assistance`, `Medicine request`, `Repositioning`, `Emergency help`).
   - Layouts: `focus4`, `horizontal2`, accessible `paginated9` (3/4 large gaze buttons per page + auto/manual page advance), `diagnostic`, `legacy`, plus guarded experimental `grid9` (strictly blocked unless `grid9_calibrated=True`; 4-quadrant calibration never unlocks `grid9`).
   - Adjustable dwell presets (`1.0s`, `1.5s`, `2.5s`), looking-away dwell reset, **Rest Eyes mode** disabling gaze triggering with non-gaze accessible resume (`Z`, Space, UI trigger, or caregiver/API resume), Dark / Light / High-Contrast themes, optional webcam PiP, calibration and tracking indicators, and non-blocking offline bilingual EN/HI speech queue.
2. **ARGUS Drive (`src/fusion/state_machine.py`, `src/sim/`, `src/runtime/app_state.py`)**
   - Physical motor output remains hard-locked to `STOP` via `DryRunMotorDriver`.
   - Urgent events in `SafetyEventSupervisor` immediately lock simulated mobility (`STOP`, `DISARMED`, arming blocked) until explicit resolution, at which point mobility still remains `DISARMED` requiring explicit arming.
   - E-STOP remains an independent latching gate that cannot be reset while an urgent alert lock or unsafe hand/tracking condition persists.
3. **ARGUS Care (`src/iot/dashboard.py`, `src/iot/protocol.py`)**
   - Separates routine needs (`NORMAL`) from urgent alerts (`URGENT`/`CRITICAL`).
   - High-visibility urgent banner, independent **Acknowledge** vs **Resolve** actions, live alert duration timer, 30-second configurable local escalation timer (mock/local adapter only), system health & mobility-lock telemetry, configurable alert sound, persistent SQLite history, and explicit medical first-aid disclaimer (`Not medical advice`).
4. **ARGUS Watch (`src/reach/watch.py`)**
   - Abstract monitoring backend contract (`WatchMonitorBackend`) with clean hooks for future YOLO / MediaPipe Pose models and deterministic replay/mock testing (`ReplayWatchBackend`).
   - Detects camera obstruction/unavailability (`CAMERA_BLOCKED`, `CAMERA_OFFLINE`), assigns explicit confidence + `SIMULATED` flags, avoids false clinical claims (never labels inactivity as unconsciousness or diagnoses seizures).
5. **ARGUS Companion (`src/reach/companion.py`)**
   - Virtual patient companion expression state machine (`IDLE`, `LISTENING`, `SPEAKING`, `ALERT`, `RESTING`), announcements, caregiver reminders (`Water`, `Medicine`, `Check-in`), and clean disabled hardware contract for future ESP32 display / speaker / servo / camera nodes.
6. **ARGUS Link (`src/iot/protocol.py`, `src/reach/mqtt_transport.py`)**
   - Preserves existing local HTTP + SQLite API while adding pluggable MQTT transport (`MockMQTTTransport` + optional `PahoMQTTTransport`) across `argus/p1/request`, `argus/p1/safety`, `argus/p1/chair`, `argus/p1/reply`, `argus/p1/companion`, and `argus/p1/device/status`.
   - Enforces versioned schemas, event deduplication, bounded queues, TLS/auth/ACL config validation, stale message expiry, and strict rejection of retained or replayed messages from authorizing mobility.

---

## 2. Safety Boundaries (Non-Negotiable Invariants)

- `physical_motor_command == "STOP"` at all times; zero hardware motor drivers enabled.
- Dashboard and MQTT never issue motor actuation commands (`/api/motor*` returns HTTP `403`, remote links cannot arm/steer/reset E-STOP).
- No raw webcam frames, landmarks, or biometric geometry arrays leave the local machine over HTTP or MQTT.
- All mock/replay alerts carry `"simulated": true` clearly in events, UI banners, and logs.
