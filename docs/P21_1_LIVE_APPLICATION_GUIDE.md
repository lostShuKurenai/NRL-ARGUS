# P21.1 — Live Application, Eye Selection & Companion Launch Guide

> **Safety Invariant:** Physical wheelchair motors stay **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Gaze is strictly for communication — never drives mobility.

---

## 1. Exact Multi-Module Launch Commands (Zero Webcam Conflicts)

Only **one** process (`ARGUS Assist` OR `ARGUS Drive` OR `Eye Lab`) may open `/dev/video0` at a time. `ARGUS Care` and `ARGUS Companion` use zero webcams and run simultaneously alongside `ARGUS Assist`.

### Option A: Single-Click Local Stack (`Assist + Care + Companion`)

1. Start **ARGUS Assist + Embedded Care Hub** (local loopback Care on `http://127.0.0.1:8765`, live camera + `paginated9`):
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --reach-profile desktop_integrated_webcam --gaze-backend gazenet_ds_cnn_onnx --threads 2 --calib-points 16 --layout paginated9
   ```
2. In a second terminal, launch **ARGUS Companion** connected to the running Care Hub (zero webcam conflict):
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_companion.py --dashboard-url http://127.0.0.1:8765 --tts
   ```
   *(Optional inline mode without a second window: append `--companion --tts` to `run_argus.py`.)*

### Option B: Authenticated Smartphone Wi-Fi Mode (`--lan`)

1. Start Assist + Authenticated LAN Care:
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus.py --reach-profile desktop_integrated_webcam --gaze-backend gazenet_ds_cnn_onnx --threads 2 --calib-points 16 --layout paginated9 --lan --prompt-auth-token
   ```
2. Pair your smartphone on local Wi-Fi at the printed `http://<LAN_IP>:8765/login` URL using your hidden token.
3. Launch Companion with the same token (`--prompt-auth-token` keeps it out of bash history/ps):
   ```bash
   QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_companion.py --dashboard-url http://127.0.0.1:8765 --prompt-auth-token --tts
   ```

### Option C: Graphical Master Launcher
```bash
QT_QPA_PLATFORM=xcb .venv/bin/python scripts/run_argus_launcher.py
```

---

## 2. Fullscreen Eye Calibration & Reliable Selection

1. Press **`[C]`** for fullscreen 9/16-point calibration (or **`[H]`** for 3-point horizontal-only calibration).
2. Watch the top quality strip (`Face/Eye`, `Lighting`, `Head`) while following the animated cyan/green bullseye.
3. Review the **Calibration Summary**:
   - **`[Enter / Space]`** Apply recommended layout (`PAGINATED_9`, `FOCUS_4`, or `HORIZONTAL_2`). Note: A 4-quadrant calibration unlocks `FOCUS_4` **only** and never unlocks `PAGINATED_9`. If vertical error fails (`RMSE > 0.070`), `HORIZONTAL_2` is automatically offered whenever horizontal accuracy reaches `>= 90%`, exposing all 9 canonical requests across pages.
   - **`[T]`** Run fast **Targeted Weak-Region Recalibration** strictly on quadrants highlighted red (`> 0.085 RMSE`).
   - **`[H]`** Switch directly to 3-point horizontal calibration.
   - **`[M]`** Fallback to Mouse diagnostic control.
4. Live Eye Selection Flow: Look at a tile -> **Candidate border** highlights -> **Dwell bar (`HOLD XX%`) + cursor arc** fills (`1.0s / 1.5s / 2.5s` presets via `[D]`) -> Giant **CONFIRM / Cancel** appears -> Look at **`CONFIRM: <Item>`** to send **one** request to Care + Companion -> Caregiver Acknowledge & Reply sync back automatically.

---

## 3. ARGUS Companion Standalone Demo & Troubleshooting

- Press keys **`[1]`–`[9]`**, **`[0]`** (or click the bottom bar buttons) in the Companion window to preview every state (`Idle`, `Connecting`, `Listening`, `Request`, `Speak`, `Reply`, `Remind`, `Alert`, `Privacy`, `Offline`) cleanly labelled **`SIMULATED DEMO`**.
- If Companion displays `AUTH NEEDED (401)`, Assist was launched with `--lan`: relaunch Companion with `--prompt-auth-token` (or remove `--lan` for local loopback pairing).
