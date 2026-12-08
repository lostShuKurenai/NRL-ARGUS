# NRL_ARGUS — Raspberry Pi 4B Deployment Preparation & Performance Audit

> [!CAUTION]
> **Hardware Status:** The target Raspberry Pi 4B is **not yet connected**. All verification to date ran on the `x86_64` Arch Linux development host (`DryRunMotorDriver`, physical motor outputs strictly `STOP`). Nothing in this document claims live ARM64 on-device verification.

---

## 1. Raspberry Pi 4B ARM64 Compatibility Audit (Task 1)

| Component | Desktop Dev Env (`x86_64`) | Raspberry Pi 4B (`aarch64` BCM2711, 4 GB RAM) | Compatibility Finding & Action |
| :--- | :--- | :--- | :--- |
| **OS & glibc** | Arch Linux | **Raspberry Pi OS 64-bit** (`Bookworm` Debian 12, `glibc 2.36`; or `Trixie` Debian 13, `glibc 2.41`) | 64-bit OS required (`uname -m == aarch64`); 32-bit `armv7l` lacks official ML wheels. |
| **Python** | `3.14.8` | **Recommended: Python `3.11`** (Bookworm system default) or **`3.12`** (supported range: `3.11`–`3.13`) | **Do NOT assume `3.14` desktop wheels exist on ARM64.** Python `3.11`/`3.12` maximize prebuilt `manylinux_aarch64` wheel coverage. |
| **MediaPipe Tasks** | `mediapipe==1.3.0` | `mediapipe>=0.10.30` (`manylinux_2_28_aarch64` wheels for Python `3.11`–`3.13`) | NRL_ARGUS uses modern MediaPipe **Tasks** (`HandLandmarker`, `FaceLandmarker`), avoiding dropped `mp.solutions`. Avoid legacy `<=0.10.21` (lacked PyPI `aarch64` wheels). |
| **OpenCV** | `opencv-contrib-python==4.14.0.94` | Bundled via `mediapipe` (`opencv-contrib-python` ARM64 PyPI wheel) | Do not install conflicting `opencv-python` alongside `mediapipe`. Install `libgl1`, `libglib2.0-0`, `libxcb-xinerama0`, `libxkbcommon-x11-0`, `v4l-utils` via `apt`. |
| **NumPy** | `numpy==2.5.5` | `numpy>=2.0,<3.0` | Compatible with `mediapipe>=0.10.30`, `onnxruntime>=1.18.0`, and `torch>=2.5.0`. |
| **PyTorch** | `torch==2.15.0+cpu` | `torch>=2.5.0` CPU-only (`--extra-index-url https://download.pytorch.org/whl/cpu`) | Needed for `models/hand_v2/hand_mlp_v2_selected.pt` (`~95 KB`); excludes `torchvision`/CUDA/training bloat. |
| **ONNX Runtime** | Optional (Colab) | `onnxruntime>=1.18.0` (`manylinux_*_aarch64`) | Ready for lightweight `ARGUS-GazeNet` ONNX deployment without GPU dependencies. |
| **Local IoT / TTS** | Stdlib `http.server` | Stdlib `http.server` + `espeak-ng` (`apt`) | Zero external web framework dependencies (`Flask`/`FastAPI` not required). |

**Excluded Desktop/Training Dependencies (`requirements_pi.txt`):** `matplotlib`, `torchvision`, `onnx` exporter, `jupyter`, `ipykernel`.

---

## 2. Lightweight Single-Process Deployment Architecture (Task 2)

Implemented in `src/runtime/pi_runtime.py` + `scripts/run_pi_deployment.py` + `configs/pi4_deployment.json`:

1. **Shared Single Webcam Capture:** Opens `/dev/video0` once (`640x480 @ 30 FPS`, `MJPG`, `buffer_size=1`, unmirrored).
2. **Zero-Backlog Latest-Frame Slot (`LatestFrameSlot`):** Background grabber holds a 1-frame slot and drops unconsumed stale frames instead of queueing laggy USB frames.
3. **Single-Process Modular Runtime (`PiLightweightRuntime`):** Avoids multi-process memory duplication (~150–300 MB savings) on 4 GB RAM while enforcing strict role isolation:
   - **Hand-Only Mobility Path (`~12 Hz` configurable):** Hand gesture MLP drives simulated `MultimodalSafetyStateMachine` (`eye=None, gaze=None` on steering decision).
   - **Eye-Only Communication Path (`~12 Hz` configurable):** Face landmarks + separate blink detector + `GazeInferenceEngine` (`"geometric"`, `"pytorch"`, or `"onnx"` with automatic fallback to `"geometric"` when trained weights are absent) + `GazeCursorSmoother` + `PatientCommunicationController` (`1.5s` dwell).
4. **CPU Thread & Memory Bounds:** Clamps `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `cv2.setNumThreads`, and `torch.set_num_threads` to `2` (out of 4 Cortex-A72 cores) so capture/UI/HTTP threads never starve; uses bounded `deque(maxlen=120)` metric buffers and periodic `gc.collect(0)`.
5. **Preserved Safety Invariants:** Every step routes through `DryRunMotorDriver` with `hardware_motors_enabled=False` and enforces physical motor output = **`STOP`**.

---

## 3. Verified-on-Laptop vs. Untested-on-ARM64 Breakdown (Task 3)

| Capability | Laptop (`x86_64`) Status | Raspberry Pi 4B (`aarch64`) Status |
| :--- | :--- | :--- |
| `PiDeploymentConfig`, `LatestFrameSlot`, `PiLightweightRuntime` | **Verified** (`unittest` + synthetic dry-run) | Untested on Pi CPU |
| Hand V2 MLP + Safe Fallback when GazeNet `.pt`/`.onnx` missing | **Verified** (`86+` automated tests) | Untested on ARM64 wheel |
| `scripts/diagnose_pi_runtime.py` & `scripts/benchmark_pi_performance.py` | **Verified** on `x86_64` host | Untested on BCM2711 |
| `scripts/install_raspberry_pi.sh` & `requirements_pi.txt` | Created & syntax-checked | **Untested** (guarded to refuse `x86_64`) |
| `V4L2` capture, Qt/XCB Wayland display on Pi OS, thermal throttling | Laptop `/dev/video0` tuned (`24.4 FPS`) | **Untested** on Pi USB host & HDMI/DSI |
| ESP32 USB-CDC Serial (`115200 8N1`, CRC-16, watchdog) | Software stub only (`hardware_enabled=False`) | **Untested** (physical hardware disabled) |

---

## 4. Calibration Diagnostic Findings (`grade=NARROW, h_span=0.0270, v_span=0.1225`) (Task 4)

Inspecting `models/gaze/gaze_calibration.json` and `src/gaze/calibration.py` + `src/eye/features.py` revealed:

1. **`h_span = 0.0270` is a derived deadband width, NOT raw gaze separation:**
   - `assess_calibration_quality` defines `h_span = img_right_threshold_x - img_left_threshold_x`.
   - Because `GazeCalibrator.finalize()` places each threshold halfway between `center_x` (`0.4831`) and the left/right median (`0.5 * (cx + user_left_x)` and `0.5 * (cx + user_right_x)`), `h_span = 0.5 * (user_left_x - user_right_x)`.
   - Therefore **`h_span = 0.0270` corresponds to an implied raw horizontal eye separation of `2 * 0.0270 = 0.0540` (`~5.4%` of eye-corner width, `~2.5–3.2 px` iris shift)** — asymmetric (`cx - right = 0.0294`, `left - cx = 0.0245`). It cleared the hard `> 0.03` rejection floor cleanly, and triggered the `< 0.04` `NARROW` quality warning without altering thresholds.
2. **Why `v_span = 0.1225` masked vertical eyelid collapse:**
   - `center_y = 0.4464`, `up_threshold_y = 0.3264` (`center_y - 0.1200` **exact fallback** triggered when `up_y >= center_y`), and `down_threshold_y = 0.4488` (margin of only **`0.0025`**!).
   - In `_iris_relative_position` (`src/eye/features.py`), vertical iris normalization divides by the upper-to-lower eyelid span (`span_y = bot_y - top_y`). When looking UP/DOWN, eyelids track the eyeball and compress `span_y`, flattening vertical sensitivity. `ARGUS-GazeNet` avoids this limitation during future ML cursor control by operating directly on `96x64` eye crops + rigid 4-eye-corner geometry.
3. **Enhancement Added:** `assess_calibration_quality()` now explicitly reports `implied_horizontal_gaze_separation`, per-side deadband margins, and `vertical_status` (`FALLBACK_TRIGGERED` / `NARROW_VERTICAL_MARGIN` / `OK`) without lowering any threshold or modifying `models/gaze/gaze_calibration.json`.

---

## 5. Estimated Raspberry Pi 4B Resource Profile (Clearly Marked Estimates)

> [!NOTE]
> Figures below are **engineering estimates** for BCM2711 (`4x Cortex-A72`, `4 GB RAM`, `640x480 MJPG`, `cpu_threads=2`), to be confirmed with `scripts/benchmark_pi_performance.py` on actual Pi hardware.

- **Estimated Runtime RAM (RSS):** ~`420–650 MB` (`<= 16%` of 4 GB RAM) in single-process mode (`Hand + Face MediaPipe Tasks + PyTorch Hand MLP + Geometric/ONNX Gaze + Localhost Dashboard`).
- **Estimated Inference Rates (decimated):** `10–15 Hz` hand inference + `10–15 Hz` face/eye inference interleaved cleanly, keeping end-to-end command confirmation well within the `500 ms` safety expiry.
- **Estimated CPU Load & Thermal Note:** ~`55–80%` aggregate across 4 cores; active cooling (heatsink + small 5V fan) recommended for sustained outdoor/sunny operation to avoid `80°C` Cortex-A72 frequency throttling.

---

## 6. Future Commands on Connected Raspberry Pi 4B

```bash
# On Raspberry Pi 4B (64-bit Raspberry Pi OS, aarch64):
git clone <repo-url> ~/NRL_ARGUS && cd ~/NRL_ARGUS
bash scripts/install_raspberry_pi.sh

# Hardware-independent verification & local CPU benchmark on Pi:
source .venv_pi/bin/activate
python -m unittest discover -s tests -v
python scripts/diagnose_pi_runtime.py --config configs/pi4_deployment.json
python scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json --iters 30

# Dry-run live camera test on Pi (physical motors remain DISABLED / STOP):
python scripts/run_pi_deployment.py --config configs/pi4_deployment.json --dashboard --fullscreen
```
