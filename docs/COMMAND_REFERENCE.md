# NRL_ARGUS Exact Verified Command Reference

All commands below were checked against real CLI parsers in `scripts/`. Use `.venv/bin/python` on Arch Linux or `.venv_pi/bin/python` on Raspberry Pi (or `bash scripts/launch_argus.sh ...` for automatic environment selection). Physical motors remain **`STOP`**.

---

## 1. Fullscreen Gaze Communication (`ARGUS Assist + Care`)

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --reach-profile desktop_integrated_webcam \
  --gaze-backend gazenet_ds_cnn_onnx \
  --threads 2 --calib-points 16 --layout paginated9 --fullscreen
```

## 2. 16-Point Eye Calibration

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --calib-points 16 --layout focus4 --fullscreen
```
*(Or press `[C]` inside any running Assist / Eye Lab window; `[T]` runs targeted weak-region refinement.)*

## 3. Horizontal-Only Calibration & Communication

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout horizontal2 --horizontal-calib --fullscreen
```
*(Or press `[H]` on the Calibration Summary overlay to run 3-point horizontal calibration.)*

## 4. `Focus4` Patient Layout

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout focus4 --fullscreen
```

## 5. `Paginated9` Patient Layout (All 9 Requests + Rest Eyes)

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout paginated9 --fullscreen
```

## 6. Authenticated Smartphone LAN Dashboard (`ARGUS Care`)

```bash
# Embedded inside ARGUS Assist (prompts privately for token, never logged):
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout paginated9 --fullscreen --lan --prompt-auth-token

# Standalone Caregiver Dashboard Server:
.venv/bin/python scripts/run_dashboard.py --lan --port 8765
```

## 7. Hand V2 Mobility Simulator (`STOP` Physical Output)

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_hand_simulator_live.py \
  --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
```

## 8. Hand V2 with Motion V4 Temporal Safety Filter

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_hand_simulator_live.py \
  --mode ai --motion-v4 --checkpoint models/hand_v2/hand_mlp_v2_selected.pt
```

## 9. Standalone Eye Lab

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_eye_diagnostic.py \
  --gaze-backend gazenet_ds_cnn_onnx --threads 2 --layout focus4 --calib-points 16 --fullscreen
```

## 10. ARGUS Companion — Local Loopback Connection

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_companion.py \
  --dashboard-url http://127.0.0.1:8765 --tts
```

## 11. ARGUS Companion — Authenticated LAN Connection

```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_companion.py \
  --dashboard-url http://127.0.0.1:8765 --prompt-auth-token --tts
```

## 12. ARGUS Watch Experimental Safety Replay (`SIMULATED`)

```bash
.venv/bin/python scripts/run_watch_replay.py --min-confidence 0.65
```

## 13. Master Graphical & Terminal Launchers

```bash
# Graphical Tkinter card launcher:
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus_launcher.py

# Portable terminal launcher (auto-selects .venv or .venv_pi):
bash scripts/launch_argus.sh
```

## 14. Headless & Hardware-Free Demo

```bash
.venv/bin/python main.py
.venv/bin/python scripts/run_argus.py --no-camera --demo --headless --no-dashboard --max-frames 5
.venv/bin/python scripts/run_p20_platform.py demo
```

## 15. Model Setup, Diagnostics, Benchmark & Automated Tests

```bash
.venv/bin/python scripts/setup_models.py --check --strict
.venv/bin/python scripts/diagnose_pi_runtime.py --config configs/pi4_deployment.json
.venv/bin/python scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json --iters 20
.venv/bin/python -m compileall -q src scripts tests main.py
bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh scripts/install_raspberry_pi.sh
.venv/bin/python -m unittest discover -s tests -v
```
