# ARGUS Reach Master Architecture

> **Source Note:** `Argus-Reach-Project-Brief.pdf` / `.md` is absent in the workspace; architecture aligns with the explicit master specification and preserved P14.1 baseline.

## 1. Six Cooperating Modules & Shared Core

1. **ARGUS Assist (`src/iot/patient_ui.py`, `src/iot/ui_assets.py`, `src/reach/speech.py`):** Accessible eye-gaze & manual patient communication across 9 canonical intents (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`) + P14 aliases, `focus4` / `horizontal2` / `paginated9` / guarded `grid9` layouts, dwell presets (`1.0s`, `1.5s`, `2.5s`), look-away cancellation, Rest Eyes mode, and non-blocking EN/HI speech queue.
2. **ARGUS Drive (`src/hand/`, `src/fusion/state_machine.py`, `src/sim/`, `src/runtime/app_state.py`):** Hand-only 2D wheelchair simulation (`Hand V2` 104D MLP default, `DryRunMotorDriver` physical `STOP` invariant, explicit local arming, `0.25s`–`0.50s` temporal confirmation, zero-delay `OPEN_PALM` / `CLOSED_FIST` STOP, tracking-loss & safety-lock disarms).
3. **ARGUS Care V3 (`src/iot/dashboard.py`, `src/iot/protocol.py`):** Mobile-first LAN-authenticated caregiver dashboard with SQLite persistence, urgent alert triage, distinct `Acknowledge` vs `Resolve`, quick caregiver replies back to Assist, reminder settings, and `HTTP 403` motor block.
4. **ARGUS Watch (`src/reach/watch.py`):** Experimental camera-based monitoring (`WatchFrameSource`, `CameraHealthMonitor`, `PoseHeuristicFallDetector`, `RepetitiveMotionAnalyzer`, `NoResponseMonitor`) emitting non-diagnostic cues with explicit `LIVE` / `RECORDED` / `SIMULATED` origin labels.
5. **ARGUS Companion (`src/reach/companion.py`, `scripts/run_companion.py`):** Expressive 10-state virtual robot-face UI reacting to typed `ReachEvent`s, reminders (zero dosage advice), privacy mode, `MultiCameraWatchFusion`, and disabled `ESP32CompanionContract`.
6. **ARGUS Link (`src/reach/mqtt_transport.py`, `src/hardware/esp32_protocol.py`):** Additive MQTT transport (`MockMQTTTransport` + optional `PahoMQTTTransport`) with recursive nested forbidden-key rejection, topic ACLs, expiry/retained/dedup guards, and `nrl_argus_uart_v1` ESP32 protocol contract (`hardware_enabled=False`).

## 2. Shared Core Services
- Typed events & module health: `src/reach/events.py` (`ReachEvent`, `ModuleHealthRegistry`)
- Centralized safety supervisor: `src/reach/supervisor.py` (`SafetyEventSupervisor`)
- State & mode isolation: `src/runtime/app_state.py` (`CentralApplicationController`)
- Registries: `src/gaze/model_registry.py`, `src/gaze/calibration_registry.py`
- Deployment profiles: `configs/argus_reach_profiles.json`, `configs/pi4_deployment.json`
