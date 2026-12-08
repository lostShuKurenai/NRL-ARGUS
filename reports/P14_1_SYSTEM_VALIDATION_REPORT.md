# NRL_ARGUS P14.1 — Complete System Validation Report

**Date:** `2026-12-08`
**Environment:** Arch Linux, AMD Ryzen 5 5500U, 8 GB RAM, `.venv` Python `3.14`
**Safety Status:** Physical motor output strictly enforced as `STOP` across all runtime, dashboard, simulator, and hardware stubs.

---

## 1. Automated Verification Summary

- **Compile Check:** `.venv/bin/python -m compileall -q src scripts tests main.py` -> exit `0`.
- **Full Regression Suite:** `.venv/bin/python -m unittest discover -s tests -v` -> **`171 / 171` OK** in `97.371s` (`0` failures, `0` errors, `0` skipped).
- **Safety & Commands Suite:** Included inside full suite and verified (`test_safety_and_commands.py`: 12/12 OK).
- **IoT / Pi / Hardware Suite:** `tests.test_p7_live_ui_and_argus_care`, `tests.test_p13_1_hw_iot_and_quant`, `tests.test_pi_deployment_and_calib_diag`, `tests.test_safety_and_commands` -> **27 / 27 OK** in `18.044s`.
- **P14 & P14.1 Regression Suite:** `tests.test_p14_advanced_suite` -> **8 / 8 OK** in `9.653s`.

---

## 2. Headless CLI Smoke Verification Matrix

| Component / Mode | Verified Invocation | Exit Code | Safety Output |
| :--- | :--- | :---: | :--- |
| Eye Lab (`focus4`, DS-CNN ONNX) | `.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --no-camera --headless --max-frames 2` | `0` | `screen_schema=v3_canthal_corner_head_compensated`, hand disabled |
| Eye Lab (`horizontal2` + horiz cal) | `.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --no-camera --headless --max-frames 2` | `0` | `HORIZONTAL_ONLY` / gate active |
| Unified ARGUS + Care LAN DB | `.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --calib-points 16 --no-camera --headless --dashboard-port 0 --db-path /tmp/p14_1_smoke.db --max-frames 3` | `0` | `"physical_motor_command": "STOP"`, dashboard active |
| Hand Simulator V4 (V2 baseline) | `.venv/bin/python scripts/run_hand_simulator_live.py --mode keyboard --no-camera --headless --max-frames 2` | `0` | `EMERGENCY STOP engaged -> STOP` |
| Hand Simulator V4 (`--motion-v4`) | `.venv/bin/python scripts/run_hand_simulator_live.py --mode keyboard --motion-v4 --no-camera --headless --max-frames 2` | `0` | `EMERGENCY STOP engaged -> STOP` |

---

## 3. Shared UI, Calibration & Simulator Refinements Verified in P14.1

1. **Shared Calibration Target Visibility Overlay (`src/iot/patient_ui.py::render_calibration_target_overlay`):** Unified high-contrast bullseye, crosshair, amber settle vs green capture arc progress ring, and `Capturing N/8` counter across both `scripts/run_eye_diagnostic.py` (`focus4`, `horizontal2`, `diagnostic`) and `src/runtime/unified_ui.py` (`scripts/run_argus.py`).
2. **Confidence-Scaled Cursor Damping (`src/gaze/screen_calibration.py::GazeCursorSmoother`):** Added `confidence: float = 1.0` scaling on adaptive EMA responsiveness (`alpha *= max(0.35, min(1.0, confidence))`) wired into both `run_eye_diagnostic.py` and `run_argus.py` to curb jitter during borderline landmark confidence frames.
3. **Simulator V4 E-STOP Banner Cleanup (`src/runtime/unified_ui.py`):** Removed duplicate Emergency STOP banner draw so `render_simulator_canvas` draws the recovery banner once cleanly (`Emergency STOP active. -> Release fist -> Press [R] -> Returns DISARMED -> Press [K] to rearm`).
4. **ARGUS Care IoT Verification:** Verified mobile PWA UI, notification sound preference selector, token auth (`/login` 401/403 enforcement), duplicate guard, priority triage, offline request queue/reconnect flush, and read-only telemetry with zero remote motor endpoints (`test_argus_care_*` all passing).
5. **Lightweight Pi 4B Bundle Preserved (`scripts/package_pi_deployment.py`):** Verified `98` runtime files (`12.527 MB` total, excluding datasets, x86 `.venv`, experimental checkpoints, and calibration backups), with laptop CPU (`Ryzen 5 5500U`) `threads=2` baseline benchmarked (`172.3 est FPS` Comm / `29.6 est FPS` Mobility) and clearly separated from unmeasured ARM64 Pi hardware testing.
