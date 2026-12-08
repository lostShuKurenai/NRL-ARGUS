# P15-R Recovery and Baseline Audit Report

**Timestamp:** `2026-12-08T15:50+05:30`
**Environment:** Arch Linux (`Linux-7.2.11-arch1-1-x86_64`), Python `3.14.8`, PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0`, OpenCV `4.14.0`, MediaPipe `1.3.0`, local `.venv`
**Hardware / Safety Status:** Physical motor output strictly `STOP` (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`). Local camera nodes `/dev/video0`, `/dev/video1` present; `espeak-ng` and `espeak` present; `node` present; `paho-mqtt`, `qrcode`, `mosquitto`, `spd-say` absent. Directory is not a Git repository; existing backup archive at `/home/dipesh/Documents/Dipesh/NRL_Backups/ARGUS_P15_INTERRUPTED_20261208_105447.tar.gz` preserved untouched.

---

## 1. Initial Audit Findings

1. **Authoritative Requirements Source:** `Argus-Reach-Project-Brief.pdf` and `Argus-Reach-Project-Brief.md` are absent under `docs/requirements/` and project directories. Scope is derived from the explicit master requirements and existing `docs/ARGUS_REACH_ARCHITECTURE.md` and `docs/ARGUS_REACH_REQUIREMENTS_MATRIX.md`.
2. **Environment & Capabilities:**
   - Python `3.14.8` in `.venv` with CPU PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0`, OpenCV `4.14.0`, MediaPipe `1.3.0`.
   - Offline speech: `/usr/bin/espeak-ng` and `/usr/bin/espeak` available; `spd-say` absent.
   - Optional packages absent: `paho`, `qrcode`, `mosquitto`.
   - RAM: `7248 MB` total, `~1683 MB` available at audit start; disk: `71 GB` free.
3. **Model & Registry Integrity:**
   - `GazeModelRegistry().audit_all()`: `7/7` ready.
   - `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`: SHA-256 `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f`, finite `(1, 2)` output on synthetic tensors.
   - `models/hand_v2/hand_mlp_v2_selected.pt`: SHA-256 `0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b`, `v3_isotropic_flex_geom_104d`, finite `(1, 7)` output on synthetic tensors.
   - `CalibrationRegistry`: saved `gazenet_ds_cnn_onnx` `p001` `1200x900` profile loaded and verified by checkpoint hash.
4. **Investigation of the 7 Previously Sandbox-Blocked Tests:**
   - In the current execution environment, loopback IPv4 TCP sockets are permitted.
   - Re-running the full 175-test suite revealed that **all 7 socket-based tests ran against real loopback `ThreadingHTTPServer` sockets**: 5 passed immediately, and **2 genuine regressions** were exposed (previously hidden when sockets were blocked or missed across edits):
     1. `tests/test_simulator_iot_and_esp32.py::test_caregiver_dashboard_localhost_iot_dedup_ack_and_motor_block`: failed because `src/iot/protocol.py` overwrote `SUPPORTED_CAREGIVER_REQUESTS` with 15 items instead of preserving the 8-item P14.1 `SUPPORTED_CAREGIVER_REQUESTS` tuple and placing the expanded Reach + legacy set in `EXTENDED_CAREGIVER_REQUESTS`.
     2. `tests/test_integration_and_patient_ui.py::test_patient_ui_end_to_end_iot_ack_tts_duplicate_and_blink_safety`: failed because `PatientCommunicationController._speak_caregiver_ack` changed the custom `tts_fn` string to `"Someone is coming for Meal"`, dropping `"acknowledged Meal"` expected by P14.1 tests.

---

## 2. Recovery Fixes Applied

1. **`src/iot/protocol.py`**:
   - Restored `SUPPORTED_CAREGIVER_REQUESTS` to the 8 P14.1 items (`Water`, `Meal`, `Washroom`, `Medicine request`, `Assistance`, `Repositioning`, `Emergency help`, `Food`).
   - Populated `EXTENDED_CAREGIVER_REQUESTS` with all 9 P15 Reach options (`Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family`) plus all 6 backward-compatible P14 aliases (`Meal`, `Washroom`, `Medicine request`, `Assistance`, `Repositioning`, `Emergency help`).
2. **`src/iot/patient_ui.py`**:
   - Updated `_speak_caregiver_ack` so custom `tts_fn` emits `"Caregiver acknowledged <request_type>. Someone is coming."`, satisfying both P14.1 regression checks and P15 `"Someone is coming"` reassurance phrasing.

---

## 3. Baseline Verification Results (After Fixes)

| Check | Outcome | Notes |
| --- | --- | --- |
| `.venv/bin/python -m compileall -q src scripts tests main.py` | Passed | Clean |
| `.venv/bin/python -m unittest discover -s tests -v` | **175 / 175 Passed** (`100.695s`) | `0` failures, `0` errors, `0` skipped; includes all 7 loopback HTTP/SQLite tests |
| `bash -n scripts/launch_intel_demo.sh` | Passed | Valid Bash syntax |
| `.venv/bin/python scripts/intel_demo_checks.py models` | Passed | `7/7` gaze registry, DS-CNN ONNX & Hand V2 hashes + synthetic inference |
| `.venv/bin/python scripts/intel_demo_checks.py reach` | Passed | Synthetic `POSSIBLE_FALL` -> arming blocked -> ack -> E-STOP -> resolve -> reset `DISARMED`, motor `STOP` |
| `.venv/bin/python main.py` | Passed | `Default=STOP`, missing-input `STOP`, `DryRunMotorDriver` |
| `.venv/bin/python scripts/argus_launcher.py diagnostics --headless` | Passed | Core artifacts healthy, `physical_motor_invariant=STOP` |
| `.venv/bin/python scripts/run_argus.py --no-camera --demo --headless --no-dashboard` | Passed | `7/7` competition demo stages passed |
| `.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --headless --max-frames 3` | Passed | `cal_mode=CONTINUOUS_CURSOR`, `sel_ok=True` |
| `.venv/bin/python scripts/run_simulator.py --mode keyboard --no-camera --headless --max-frames 3` | Passed | Clean dry-run startup/shutdown |

---

## 4. Open P15-R -> P15 Gaps Identified for Next Milestone

- Canonical 9-request schema with explicit alias mapping (`Meal`->`Food`, `Washroom`->`Toilet`, `Assistance`/`Emergency help`->`Help`, `Medicine request`->`Medicine`), preventing cross-alias duplicate pending requests, and full metadata (`patient_id`, `device_id`, `label_en`, `label_hi`, `delivery_state`, `acknowledgement_state`, `resolution_state`).
- Caregiver Dashboard V3 request resolution (`RESOLVED`), caregiver reply presets (`Someone is coming`, `Please wait`, `Request received`, `Assistance provided`) delivered back to Assist UI & speech, Companion status & reminder controls, and Care/Camera health visibility.
- Unified UI `Ask` / `Drive` / `Care` screen separation and accessible page navigation / tracking confidence display.
- Extended P15 validation suite, reports (`P15_ASSIST_IMPLEMENTATION_REPORT.md`, `P15_CARE_VALIDATION_REPORT.md`), and user guides (`ARGUS_ASSIST_USER_GUIDE.md`, `ARGUS_CARE_USER_GUIDE.md`).
