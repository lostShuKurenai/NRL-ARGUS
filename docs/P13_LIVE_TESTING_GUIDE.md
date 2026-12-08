# NRL_ARGUS P13 Live Testing & Honest Deployment Guide

**Last Verified:** `2026-12-07`  
**Motor Hardware Status:** Physically disabled (`STOP`) at all times.

---

## 1. Exact Copy-Paste Launch Commands

### Calibration & Standalone Eye Tracking Lab (`C` to calibrate)
```bash
# Geometric V3 baseline (horizontal strong; vertical lower resolution on webcam)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend geometric --calib-points 9

# Full GPU DS-CNN ONNX (Recommended low-CPU / Pi-ready candidate, 0 drops @ 30fps)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --threads 4 --calib-points 9

# Full GPU DS-CNN PyTorch
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_full --threads 4 --calib-points 9

# Full GPU MobileNetV3 ONNX (~35-40% higher RAM than DS-CNN ONNX)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_mobilenetv3_onnx --threads 4 --calib-points 9

# Experimental Hybrid Gaze V2 (ONNX sub-engines by default)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend hybrid_gaze_v2 --threads 4 --calib-points 9

# Experimental Bounded GazeNet V3 (load-only research model, unpromoted)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_v3 --threads 4 --calib-points 9
```

### Unified Patient Application + ARGUS Care Smartphone LAN Dashboard
```bash
# Fullscreen Focus-4 UI with DS-CNN ONNX + LAN dashboard QR/token auth
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --threads 4 --calib-points 9

# Horizontal-2 Zero-Vertical-Dependency UI (auto-scan + Left/Right gaze)
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --scan-seconds 4.5 --lan --threads 4

# Engineering Diagnostic HUD
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout diagnostic --lan --threads 4
```

### Unified CLI Flag Reference (Blocker 5 & Checkpoint Consistency Resolved)
- **Gaze checkpoint override:** Both `run_argus.py` and `run_eye_diagnostic.py` accept `--checkpoint <path>` and `--gazenet-checkpoint <path>` interchangeably.
- **Hand classifier vs MediaPipe task file:** `run_argus.py` accepts `--hand-checkpoint <path.pt>` (keeping `--hand-model` as a backward-compatible alias). Standalone hand scripts (`run_hand_simulator_live.py`, `run_simulator.py`) use `--checkpoint <path.pt>` for the MLP classifier and `--hand-model <hand_landmarker.task>` for MediaPipe Hands.

---

## 2. Calibration V4 Protocol & Live Testing Checklist
1. Position webcam centered above display (`~50–65 cm`), keep face evenly lit with eyes uncovered.
2. Start `run_eye_diagnostic.py` or `run_argus.py`, press **`C`**, and fixate calmly on all 9/16 grid targets.
   - Calibration profiles are isolated in `models/gaze/registry/` by `(user_id, gaze_backend, camera_signature, checkpoint_sha256, screen_geometry, preprocessing_version)` — switching PyTorch vs ONNX vs geometric checkpoints never reuses a mismatched profile.
   - Do **not** evaluate calibration from synthetic/unit-test results; inspect the reported `horizontal_rmse_norm`, `vertical_rmse_norm`, `calibration_coverage`, and `calibration_confidence` printed after live `[C]` collection.
3. If vertical RMSE remains `> 0.08` normalized units in user lighting/glasses conditions, switch immediately via **`L`** or `--layout horizontal2` to operate reliably using Left/Right horizontal gaze + auto-scan.
4. For ARGUS Care smartphone pairing (`--lan`), open the printed LAN `/login` URL and token on the phone browser; verify heartbeat fields (`tracking_quality`, `calibration_quality`, `calibration_mode`, `simulated_direction`, and `actual_motor_command == STOP`).
