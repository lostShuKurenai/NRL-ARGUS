# Changelog — NRL_ARGUS

## v0.1.0-alpha — Public GitHub Release Staging & Raspberry Pi 4B Deployment Engineering (P22 Baseline)

> [!CAUTION]
> **Experimental Research Prototype:** `v0.1.0-alpha` is **NOT** a certified medical device, has **NOT** undergone clinical patient trials, and enforces physical wheelchair motor output = **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Live human eye calibration trials and physical Raspberry Pi 4B (`aarch64`) hardware execution remain operator-gated pending target hardware setup.

### Highlights & Modules Included
- **ARGUS Assist & Accessible UI (`src/iot/patient_ui.py`, `src/iot/ui_assets.py`, `src/reach/speech.py`):**
  - 9 canonical patient communication intents (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`) + P14 aliases + bilingual English/Hindi (`Devanagari`) pictograms.
  - Layout-specific independent calibration gating (`FOCUS_4`, `HORIZONTAL_2` covering all 9 requests across Pages 1–6, `PAGINATED_9`, experimental `GRID_9`, `DIAGNOSTIC`).
  - Fullscreen Calibration Wizard with settle/capture progress, ambient lighting/face/head guidance, quadrant error summary, and `[T]` targeted weak-region recalibration (`src/gaze/screen_calibration.py`).
  - 8-step gaze dwell workflow (`1.0s` / `1.5s` / `2.5s` presets) with blink pause, tracking-loss/saccade cancellation, and 50/50 `CONFIRM` / `Cancel` modal confirmation.
- **ARGUS Drive Simulator (`src/hand/`, `src/fusion/state_machine.py`, `src/sim/`):**
  - Hand-only 2D differential-drive wheelchair simulation (`Hand V2` 104D MLP), explicit manual arming, temporal hold confirmation, zero-delay `OPEN_PALM`/`CLOSED_FIST` `STOP`, obstacle/tracking-loss disarms, and latched Emergency STOP reset.
- **ARGUS Care V3 (`src/iot/dashboard.py`, `src/iot/protocol.py`, `src/iot/lan_security.py`):**
  - Loopback-by-default web dashboard with SQLite persistence, distinct Acknowledge vs Resolve states, caregiver quick replies synced back to Assist + TTS, reminders, optional authenticated `--lan` smartphone mode, and unconditional `HTTP 403` motor block.
- **ARGUS Companion (`src/reach/companion.py`, `scripts/run_companion.py`):**
  - 11-state animated bedside virtual robot interface (`CONNECTING`, `IDLE`, `REQUEST_RECEIVED`, `CAREGIVER_REPLY_RECEIVED`, etc.), exponential reconnect backoff, `401` token guidance, zero webcam contention, and clickable `[1-9, 0]` `SIMULATED DEMO` controls.
- **ARGUS Watch & ARGUS Link (`src/reach/watch.py`, `src/reach/mqtt_transport.py`, `src/hardware/esp32_protocol.py`):**
  - Experimental camera health/pose/motion replay (`SIMULATED`/`RECORDED` explicit origin tags) + hardened MQTT topic-ACL/forbidden-key bridge and UART hardware stub (`hardware_enabled=False`).
- **P22 Release & Raspberry Pi 4B Tooling:**
  - Portable working-directory resolution (`src/runtime/paths.py`), SHA-256 model provisioning (`models/MODEL_MANIFEST.json`, `scripts/setup_models.py`), idempotent Pi installer (`scripts/install_raspberry_pi.sh`), portable launcher (`scripts/launch_argus.sh`), expanded hardware diagnostics (`scripts/diagnose_pi_runtime.py`) & benchmark (`scripts/benchmark_pi_performance.py`), license/security docs, and GitHub Actions public CI workflow.

### Verified Baseline & Known Limitations
- **Full Local Automated Validation (Ryzen 5 5500U Arch Linux + local models):** `211 / 211` tests passing (`0` failures, `0` errors, `0` skipped) in `~114.260s` (`P21.1` baseline); real-time synthetic endurance verified for `60.121s` (`0` errors, `0` unintended moves; full `30m` endurance pending user run).
- **Single-Participant Hand V2 Caveat:** `Hand V2` `91.00%` accuracy was measured on held-out session `s06` of single participant `p001`; multi-participant generalization (`p002..p010+`) is unmeasured.
- **Model Provisioning Requirement:** Public Git excludes binary `.pt`/`.onnx`/`.task` weights and private `p001` files. Clone users run `python scripts/setup_models.py --download` for Apache-2.0 MediaPipe `.task` files and `--from-archive <bundle>` for `argus_gazenet_best.onnx` + `hand_mlp_v2_selected.pt`.
- **Raspberry Pi 4B (`aarch64`) Status:** Not yet executed on physical BCM2711 hardware; install/wheel/FPS measurements on Pi remain pending target hardware setup.
