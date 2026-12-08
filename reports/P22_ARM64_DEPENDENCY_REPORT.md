# P22 ARM64 Dependency & Runtime Compatibility Report (`requirements_pi.txt`)

> [!IMPORTANT]
> **Physical Verification Disclosure:** All runtime package checks recorded here were inspected against upstream packaging metadata and tested cleanly on **`x86_64` Arch Linux (Python `3.14.8`)**. Target **Raspberry Pi 4B (`aarch64`, 64-bit Raspberry Pi OS Bookworm Python `3.11` / Trixie `3.13`)** wheel installation and live throughput **must be confirmed on physical hardware** via `scripts/install_raspberry_pi.sh` and `scripts/diagnose_pi_runtime.py`.

---

## 1. Layered Raspberry Pi Dependency Matrix

| Category | Packages in `requirements_pi.txt` / OS `apt` | Role & Purpose | Excluded Bloat | ARM64 Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **OS System Packages (`apt`)** | `python3-venv`, `python3-pip`, `v4l-utils`, `libgl1`, `libglib2.0-0`, `libxcb-xinerama0`, `libxkbcommon-x11-0`, `libxcb-cursor0`, `espeak-ng` | Virtualenv tooling, UVC camera control, Qt5/XCB GUI rendering libraries, optional offline EN/HI speech | System-wide `pip` overrides (`--break-system-packages`) avoided | Pending Pi 4B execution |
| **Core Numeric & Vision** | `numpy>=2.0,<3.0`, `mediapipe>=0.10.30`, `pillow>=10.0.0` | Matrix math, MediaPipe Tasks (`FaceLandmarker`/`HandLandmarker`, bundles OpenCV), Devanagari font rendering | Separate `opencv-python` omitted to avoid dual `cv2` wheel clash | Pending Pi 4B execution (`manylinux_2_28_aarch64` wheel family targeted) |
| **Inference Engines** | `onnxruntime>=1.18.0`, `torch>=2.5.0` (`--extra-index-url .../whl/cpu`) | `gazenet_ds_cnn_onnx` FP32 ONNX Runtime + `Hand V2` 104D MLP PyTorch CPU inference | `torchvision`, CUDA packages, `onnx` exporter, `matplotlib`, `jupyter` | Pending Pi 4B execution (CPU-only wheel index avoids CUDA bloat) |
| **Optional IoT / MQTT / Serial / QR** | `paho-mqtt>=1.6.1`, `pyserial>=3.5`, `qrcode>=7.4` | Optional `PahoMQTTTransport`, `nrl_argus_uart_v1` serial contract, terminal URL QR codes | Optional offline `sounddevice` omitted unless USB audio required | Lazy imports verified when absent (`paho-mqtt`, `serial`, `qrcode` missing cleanly on laptop) |

---

## 2. PyTorch vs Future ONNX Consideration for Hand V2

- `models/hand_v2/hand_mlp_v2_selected.pt` is `95,721 B` (`22,151` params) and runs reliably via CPU PyTorch (`~0.1 ms` on laptop).
- Keeping `torch>=2.5.0` CPU-only in `requirements_pi.txt` preserves exact compatibility with Hand V2 without risking numerical drift; if RAM pressure on 4 GB Pi warrants removing PyTorch later, an independently parity-tested ONNX export of Hand V2 must be validated first (not silently substituted).
