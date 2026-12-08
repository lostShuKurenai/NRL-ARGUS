# Raspberry Pi 4B Installation Guide — NRL_ARGUS (`v0.1.0-alpha`)

> [!CAUTION]
> **Experimental Prototype Notice:** NRL_ARGUS enforces physical motor output = **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Never connect or energize physical wheelchair actuators using this software release.

> [!NOTE]
> **Hardware Verification Disclosure:** All automated suite checks to date ran on `x86_64` Arch Linux. Physical BCM2711 Raspberry Pi 4B (`aarch64`) package installation, camera capture FPS, and thermal telemetry must be verified on your actual Pi unit using the diagnostic tools below.

---

## Part A — Required & Optional Hardware

### Required
- **Raspberry Pi 4 Model B** (`4 GB RAM` minimum recommended)
- **Official USB-C 5.1 V / 3.0 A Power Supply** (prevents undervoltage throttling during camera + AI loads)
- **microSD Card** (`32 GB+`, Class 10 / A1 / A2)
- **USB Webcam** (UVC MJPG `640x480 @ 30 FPS` compatible)
- **HDMI Display** (`800x480`, `1024x600`, or `1200x900`+ touch/patient monitor)

### Optional
- **Trusted Private Wi-Fi Router** (WPA2/WPA3 LAN for Caregiver smartphone web UI; never public/open Wi-Fi)
- **USB Keyboard & Mouse** (initial setup, `[C]` calibration start, `[M]` mouse fallback)
- **Active Cooling (Heatsink + Small 5 V Fan)** (recommended to keep SoC under `80 °C` thermal throttling)
- **External Speaker / USB Audio** (optional `espeak-ng` English/Hindi voice announcements)

---

## Part B — Operating System Setup (`Raspberry Pi OS 64-bit`)

1. Flash **Raspberry Pi OS with Desktop (64-bit / Debian Bookworm recommended, Python 3.11; Trixie 3.13 also supported)** using Raspberry Pi Imager.
   - Do **NOT** use 32-bit (`armv7l`) Raspberry Pi OS — MediaPipe/ONNX Runtime ARM64 wheels require 64-bit `aarch64`.
2. Complete first-boot setup, connect to your trusted WPA2/WPA3 Wi-Fi network, and connect your HDMI display + USB webcam.
3. Update OS packages and verify architecture & Python version in a Pi terminal:
   ```bash
   sudo apt-get update && sudo apt-get upgrade -y
   uname -m          # Must print: aarch64
   python3 --version # Recommended: Python 3.11.x (supported: 3.11–3.13)
   ```

---

## Part C — Clone Repository

Replace `<YOUR_GITHUB_USERNAME>` with the published GitHub owner handle:

```bash
cd ~
git clone https://github.com/<YOUR_GITHUB_USERNAME>/NRL-ARGUS.git
cd NRL-ARGUS
```

---

## Part D — Install Project & Virtual Environment

Run the idempotent ARM64 installer (preview first with `--dry-run` if desired):

```bash
bash scripts/install_raspberry_pi.sh
```

What this installer does:
- Confirms `uname -m == aarch64`, Python `3.11–3.13`, RAM (`>= 3.2 GB` warning threshold), and free disk (`>= 2048 MB`).
- Prompts before installing OS prerequisites (`python3-venv`, `v4l-utils`, `libgl1`, `libglib2.0-0`, `libxcb-xinerama0`, `libxkbcommon-x11-0`, `libxcb-cursor0`, `espeak-ng`). Pass `--yes` to skip prompt.
- Creates `.venv_pi` cleanly without `sudo pip` or `--break-system-packages`.
- Installs lean runtime dependencies from `requirements_pi.txt`.
- Reuses `.venv_pi` safely if re-run (use `--repair` if a virtual environment becomes corrupted).

### Provision Models on Raspberry Pi

Because large binaries and non-commercial (`CC BY-NC-SA 4.0`) MPIIFaceGaze-trained checkpoints are excluded from public Git:

```bash
source .venv_pi/bin/activate

# 1. Download official Apache-2.0 MediaPipe landmarkers (face + hand)
python scripts/setup_models.py --download

# 2. Import privately transferred neural weights exported from your dev laptop:
#    On dev laptop: python scripts/setup_models.py --export-bundle argus_private_models.tar.gz
#    Copy argus_private_models.tar.gz to Raspberry Pi via scp/USB, then:
python scripts/setup_models.py --from-archive ~/argus_private_models.tar.gz --strict
```

---

## Part E — Verify Installation

```bash
source .venv_pi/bin/activate

# 1. Verify Python dependencies & model SHA-256 hashes
python scripts/setup_models.py --check --strict

# 2. Run headless dry-run safety verification (physical output STOP)
python main.py

# 3. Inspect OS, RAM, thermal/throttling flags, V4L2 camera formats & network readiness
python scripts/diagnose_pi_runtime.py --config configs/pi4_deployment.json --probe-camera

# 4. Run hardware-independent Raspberry Pi CPU benchmark (outputs real ARM64 timings once on Pi)
python scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json --iters 20
```

---

## Part F — Launch Applications (`scripts/launch_argus.sh`)

```bash
# 1. Patient Gaze Communication (Pi single-device low-memory Focus4 profile)
bash scripts/launch_argus.sh assist

# 2. Communication-Only Pi Profile (locks out mobility module)
.venv_pi/bin/python scripts/run_argus.py --reach-profile pi4_communication_only --fullscreen

# 3. Hand Gesture Mobility Simulator (physical motors ALWAYS STOP)
bash scripts/launch_argus.sh drive

# 4. Standalone Caregiver LAN Dashboard
bash scripts/launch_argus.sh care --lan --port 8765

# 5. ARGUS Companion Virtual Face (run in second terminal alongside Assist; no webcam needed)
bash scripts/launch_argus.sh companion --dashboard-url http://127.0.0.1:8765 --tts
```

---

## Part G — Smartphone IoT Setup (`ARGUS Care`)

1. Ensure the Raspberry Pi and caregiver smartphone share the same **trusted private WPA2/WPA3 Wi-Fi**.
2. Launch Assist/Care with `--lan --prompt-auth-token`:
   ```bash
   .venv_pi/bin/python scripts/run_argus.py --reach-profile pi4_single_device --lan --prompt-auth-token --fullscreen
   ```
3. On the smartphone browser, open `http://<PI_LAN_IP>:8765/login` and enter the private token typed at startup (QR codes never embed credentials).
4. **Browser Notification Note:** Mobile browsers often restrict Web Audio and background polling notifications when the screen locks or over plain HTTP; keep the Care web page open or configure local HTTPS (`--tls-cert` / `--tls-key` or reverse proxy in `docs/LAN_DASHBOARD_SECURITY_PROFILE.md`).

---

## Part H — Eye Calibration on Raspberry Pi Display

1. Press **`[C]`** to start the Fullscreen Calibration Wizard (`9` points default on Pi; pass `--calib-points 16` for denser fitting).
2. Watch the top quality header (`Face/Eye`, `Lighting`, `Head`) and follow each pulsing target cleanly through `SETTLE` -> `CAPTURE`.
3. Inspect the **Calibration Summary**:
   - **`FOCUS_4`** unlocks strictly from 2x2/4-quadrant approval and never unlocks `PAGINATED_9`.
   - **`PAGINATED_9`** requires passing `evaluate_paginated9_reliability()` (`>= 85%` on 3-column + top-nav zones).
   - If vertical gaze error fails (`RMSE > 0.070`) while Horizontal L/R reaches `>= 90%`, **`HORIZONTAL_2`** is automatically recommended (`[Enter]` accepts; Pages 1–6 cover all 9 requests + `Rest Eyes`).
   - Press **`[T]`** to recalibrate only weak red quadrants (`RMSE > 0.085`), or **`[H]`** for 3-point horizontal calibration.

---

## Part I — Safe Updating From GitHub

```bash
cd ~/NRL-ARGUS
git pull --ff-only origin main
bash scripts/install_raspberry_pi.sh --yes
.venv_pi/bin/python scripts/setup_models.py --check --strict
.venv_pi/bin/python -m compileall -q src scripts tests main.py
```

---

## Part J — Troubleshooting

| Symptom | Likely Cause & Fix |
| :--- | :--- |
| **`GUI display not detected`** | Running over SSH without an active desktop display. Run from the Pi HDMI desktop terminal or set `DISPLAY=:0`, or pass `--headless` for diagnostics (`health`, `diagnose`, `demo`, `care`). |
| **Missing / busy camera (`/dev/video0`)** | Ensure USB webcam is plugged in (`v4l2-ctl --list-devices`) and only ONE vision app (`Assist`, `Drive`, or `Eye Lab`) is running at once. |
| **Incompatible `mediapipe` or `torch` wheel** | Confirm `uname -m == aarch64` (64-bit OS) and Python `3.11–3.13` (`python3 --version`). Use `.venv_pi` created cleanly via `--repair`. |
| **Qt plugin failure (`xcb` / `wayland`)** | Override explicitly: `ARGUS_QT_QPA_PLATFORM=xcb bash scripts/launch_argus.sh assist` or `WAYLAND_DISPLAY` check. |
| **Out-of-memory / pip build killed** | Enable temporary `1–2 GB` swap on Raspberry Pi OS while installing wheels, keep `cpu_threads=2`, and avoid running heavy desktop browsers concurrently during inference. |
| **`under_voltage_now: true` in diagnostics** | Upgrade USB-C cable/adapter to an official `5.1 V / 3.0 A` Raspberry Pi PSU. |
| **`[MISSING] gazenet_ds_cnn_onnx` / `hand_v2_selected`** | Run `python scripts/setup_models.py --download` for `.task` files and `--from-archive <bundle>` for private weights. |
| **Calibration blocked (`DIAGNOSTIC_ONLY`)** | Improve even front lighting, center head ~`50–70 cm` from webcam, press `[T]` to refine red quadrants or `[H]` for `HORIZONTAL_2`. |
| **Companion `AUTH NEEDED (401)`** | Assist launched with `--lan`: relaunch Companion with `--prompt-auth-token` using the same session token, or omit `--lan` for local loopback. |
