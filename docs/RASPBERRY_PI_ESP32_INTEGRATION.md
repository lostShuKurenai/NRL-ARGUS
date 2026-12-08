# NRL_ARGUS — Raspberry Pi & ESP32 Hardware Integration Contract (Preparation Only)

> [!CAUTION]
> **Current Project Status:** Software-only development. Physical motor outputs, USB serial actuation, and GPIO remain **strictly disabled** (`DryRunMotorDriver` active; `SerialESP32MotorDriver` is a software-only interface contract stub with `hardware_enabled=False`).

---

## 1. Raspberry Pi Software Requirements (ARM64 Target)

- **Target Hardware:** Raspberry Pi 4B / 5 (4–8 GB RAM, 64-bit Raspberry Pi OS Bookworm / Ubuntu Server ARM64).
- **Important Wheel & Runtime Constraint:**
  - Do **NOT** assume x86_64 desktop PyTorch (`torch==2.15.0+cpu`) or desktop `mediapipe==1.3.0` PyPI wheels will install or run identically on Raspberry Pi ARM64.
  - Before deployment on ARM64, benchmark and verify native ARM64 builds:
    - Hand/Face landmarkers via ARM64-compatible MediaPipe / LiteRT (`tflite-runtime` / `ai-edge-litert`) C++/Python bindings.
    - Gesture MLP exported to ONNX (`onnxruntime` ARM64) or TorchScript/ARM64 `torch` wheel verified on target CPU.
- **Process Isolation & Priorities:**
  - Run vision + safety state machine in the primary Python process (`nice` priority, `V4L2 MJPG` capture).
  - Run local caregiver dashboard (`scripts/run_dashboard.py`) bound strictly to `127.0.0.1` (no external cloud dependency; optional local LAN access only via explicit reverse proxy if later approved).
  - Never transmit raw camera frames or biometric landmarks over telemetry.

---

## 2. Camera and Display Interfaces

- **Camera Interface:**
  - Primary: USB UVC webcam via Linux V4L2 (`/dev/video0`), `640x480` @ `30 FPS`, `fourcc="MJPG"`, `buffer_size=1`, `camera_mirrored=false` (locked unmirrored convention), with `exposure_dynamic_framerate=0` where lighting permits to maintain `>= 24 FPS` without USB bandwidth saturation.
  - Optional: Raspberry Pi CSI camera via `libcamera` / `picamera2` wrapped behind `src/camera/base.py` (`CameraSource`) returning `CameraFrame` with monotonic timestamps.
- **Display Interfaces:**
  - Local Operator Display: HDMI/DSI touchscreen rendering `1200x900` aspect-preserving OpenCV HUD (`src/camera/display.py`) or lightweight local UI.
  - Caregiver Display: Local web browser or tablet viewing `http://127.0.0.1:8765` (`CaregiverDashboardServer`).

---

## 3. Proposed USB Serial Protocol (Raspberry Pi ↔ ESP32)

- **Physical Link:** USB-CDC Serial (`/dev/ttyUSB0` or `/dev/ttyACM0`), `115200 baud`, `8N1`, hardware flow control disabled, newline-delimited (`\n`) ASCII JSON frames (`<= 256 bytes`), protected by a deterministic CRC-16/CCITT hex checksum.
- **Frame Format (Pi → ESP32):**

```json
{
  "proto": "nrl_argus_uart_v1",
  "type": "CMD",
  "seq": 1042,
  "ts_ms": 1733489001234,
  "ttl_ms": 250,
  "cmd": "STOP",
  "estop": true,
  "crc16": "4A9F"
}
```

- **Heartbeat Frame (Pi → ESP32 at `10–20 Hz` when idle):**
  - `"type": "HEARTBEAT"`, `"cmd": "STOP"`, monotonic `"seq"`, `"ttl_ms": 250`.
- **Telemetry ACK Frame (ESP32 → Pi at `10–20 Hz`):**

```json
{
  "proto": "nrl_argus_uart_v1",
  "type": "ACK",
  "ack_seq": 1042,
  "esp32_state": "SAFE_STOP",
  "hw_estop_engaged": false,
  "watchdog_tripped": false,
  "crc16": "B102"
}
```

---

## 4. Sequence Numbers, Expiry, Heartbeat & Watchdog Requirements

1. **Monotonic Sequence Numbers (`seq`):**
   - Pi increments `seq` strictly by `+1` per frame.
   - ESP32 rejects duplicate, out-of-order, or backward `seq <= last_accepted_seq` (except explicit `E-STOP` which is always honored immediately).
2. **Command Expiry (`ttl_ms <= 250 ms`):**
   - Every movement packet carries `ttl_ms` (default `250 ms`, max `500 ms`).
   - ESP32 compares `now_ms - packet_rx_ms > ttl_ms` and drops to `STOP` immediately if expired; no velocity coasting.
3. **Heartbeat (`10–20 Hz`):**
   - Pi must emit either a fresh `CMD` or `HEARTBEAT` at least every `100 ms` (`10 Hz`).
4. **ESP32 Hardware & Firmware Watchdog (`<= 250 ms`):**
   - ESP32 boots in `SAFE_STOP` (motor PWM = `0`, H-bridge `EN` = `LOW`).
   - Both a FreeRTOS task watchdog (`<= 250 ms` since last valid CRC-checked `CMD`/`HEARTBEAT`) and ESP32 hardware TWDT enforce immediate `STOP` on timeout, USB disconnect, or malformed CRC.

---

## 5. Emergency Stop & Fault Recovery Behavior

- **Hardware Inline E-STOP:** A physical normally-closed (NC) mushroom E-STOP switch wired inline with motor power / H-bridge hardware enable (`EN`), independent of Python, Linux, USB, and ESP32 firmware.
- **Software E-STOP (`estop: true`):** Immediately halts motors on ESP32 (`STOP`), latches `EMERGENCY_STOP` on both Pi and ESP32, and rejects any subsequent movement packets until an explicit operator reset sequence transitions strictly to `DISARMED + STOP`.
- **Direction Safety:** `BACKWARD` remains **simulation-only** (`hardware_allowed: false` in `configs/gesture_vocabulary.json`) until rear obstacle sensing is added.

---

## 6. Separate Driver Interfaces (`src/hardware/`)

- **`DryRunMotorDriver` (`src/hardware/base.py`):** Software-only sink used across all current testing, benchmarks, simulator, and dashboard workflows.
- **`SerialESP32MotorDriver` (`src/hardware/esp32_protocol.py`):** Pure software contract implementing framing, `seq` tracking, `ttl_ms`, CRC-16 serialization, and `hardware_enabled=False` enforcement so future hardware bring-up can be tested against a mock transport without modifying safety logic.
