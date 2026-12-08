# P25 — Raspberry Pi 4B (4 GB RAM / ARM64) First-Boot Deployment Guide

> **Safety Invariant:** Physical motor output MUST remain **`STOP`** (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Never wire or energize physical wheelchair motors during initial Raspberry Pi software bring-up.

## 1. Target Hardware & OS Assumptions

- **Board:** Raspberry Pi 4 Model B (`4 GB RAM`, `aarch64` 64-bit)
- **OS:** 64-bit Raspberry Pi OS Bookworm (`Python 3.11`) or Trixie (`Python 3.13`)
- **Supported Bundle (`scripts/package_pi_deployment.py`):** `116` runtime files totaling **`12.805 MB`**, verified with `0` missing files and `0` SHA-256 mismatches (excludes raw training datasets, `.venv`, exports, and backup checkpoints).
- **Primary Desktop vs Pi Differences:**
  - Development laptop (`x86_64`, Python `3.14.8`) uses desktop `.venv`. **Never run `scripts/install_raspberry_pi.sh` on x86_64.**
  - Raspberry Pi creates `.venv_pi` using `requirements_pi.txt` (`numpy>=2.0,<3.0`, `mediapipe>=0.10.30`, `onnxruntime>=1.18.0`, CPU `torch>=2.5.0`) + OS packages (`v4l-utils`, `libgl1`, `libglib2.0-0`, `libxcb-xinerama0`, `libxkbcommon-x11-0`, `espeak-ng`).

## 2. Transfer & First-Boot Installation

1. On the development laptop, stage the clean runtime bundle:
   ```bash
   .venv/bin/python scripts/package_pi_deployment.py --out-dir /tmp/argus_pi_bundle --overwrite
   ```
2. Transfer `/tmp/argus_pi_bundle` to the Raspberry Pi (e.g., `/home/pi/ARGUS_Reach`).
3. On the Raspberry Pi (`aarch64` shell):
   ```bash
   cd ~/ARGUS_Reach
   bash scripts/install_raspberry_pi.sh
   ```
   The installer asserts `uname -m == aarch64`, checks `3.11 <= Python <= 3.13`, installs Qt/XCB + `espeak-ng`, builds `.venv_pi`, and runs `scripts/diagnose_pi_runtime.py`.

## 3. Selecting a Deployment Profile (`configs/argus_reach_profiles.json`)

| Profile | Role | Layout / Notes |
| :--- | :--- | :--- |
| `pi4_single_device` | All-in-one chair Pi (`<= 2400 MB` RAM limit) | `focus4` layout, `2` threads, DS-CNN ONNX + Hand V2 |
| `pi4_mobility_sim` | Hand gesture mobility simulator only | `2` threads, Hand V2 only, physical STOP |
| `pi4_distributed_chair` | Chair Assist + Drive node (`p1`) | `paginated9`, `paho_mosquitto` (`argus/p1/*`) |
| `pi4_distributed_room_watch` | Room Watch + Care hub (`can_arm_mobility=false`) | Experimental Watch + Care (`argus/p1/*`), **no mobility arming** |

Launch single-device Assist + Care with:
```bash
source .venv_pi/bin/activate
export QT_QPA_PLATFORM=xcb
python scripts/run_argus.py --reach-profile pi4_single_device --lan --prompt-auth-token
```

## 4. First-Boot Verification Checklist (Unmeasured on Pi Hardware Until Run)

1. Confirm V4L2 camera detection (`v4l2-ctl --list-devices`) and single-consumer webcam lock.
2. Confirm DS-CNN ONNX FP32 (`argus_gazenet_best.onnx`) initializes cleanly on ARM64 (`>= 2` CPU threads) — do **not** enable unvalidated INT8 quantization on patient runs.
3. Measure actual live webcam FPS, end-to-end latency, CPU temperature (`vcgencmd measure_temp`), and RSS memory under `pi4_single_device`.
4. Pair a smartphone browser on the local Wi-Fi network using the printed Caregiver URL + private token (`/login`).
5. Hardware motor/ESP32 bench testing requires separate clinician/engineering sign-off and independent NC E-STOP wiring (`docs/ARGUS_HARDWARE_BENCH_TEST_PLAN.md`).
