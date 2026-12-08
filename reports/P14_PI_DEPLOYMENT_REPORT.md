# NRL_ARGUS P14 — Raspberry Pi 4B Optimization & Deployment Report (Milestone J)

**Target Hardware:** Raspberry Pi 4 Model B (4 GB RAM, BCM2711 Quad-Core ARM Cortex-A72, Raspberry Pi OS 64-bit `aarch64` Bookworm Python 3.11 / Trixie 3.13)
**Safety Invariant:** Physical motor actuation disabled (`STOP`).

> [!IMPORTANT]
> **Measurement Honesty Notice:** All runtime timings and RSS values below were measured on the **x86_64 development laptop** (AMD Ryzen 5 5500U, 8 GB RAM) using `scripts/generate_p14_reports.py`. Actual Raspberry Pi 4B (`aarch64`) FPS and thermal behavior MUST be benchmarked directly on physical Pi hardware (`scripts/benchmark_pi_performance.py`). Do NOT treat laptop FPS as Raspberry Pi FPS.

---

## 1. Storage & Lightweight Deployment Bundle Optimization

- **Full Development Workspace (`du -sh .`):** `1.6 GB` (includes `data/` training features, `.venv/` x86 packages, experimental V3/Stage-B/MobileNetV3 checkpoints, `exports/`, and backup logs).
- **Lightweight Runtime Package (`scripts/package_pi_deployment.py`):**
  - **Bundled Files:** `98` runtime-essential files
  - **Total Size:** **`12.527 MB`** (`13,135,048` bytes — **>125x storage reduction**)
  - **Breakdown:**
    - `models/` (`11.538 MB`): `face_landmarker.task`, `hand_landmarker.task`, `hand_mlp_v2_selected.pt` (`96 KB`), FP32 `argus_gazenet_best.onnx` (`420 KB`), and active calibration JSONs
    - `src/` (`0.766 MB`): core vision, fusion, IoT, simulator, UI runtime modules
    - `scripts/` (`0.175 MB`): `run_argus.py`, `run_eye_diagnostic.py`, `run_hand_simulator_live.py`, `run_simulator.py`, `run_dashboard.py`, `diagnose_pi_runtime.py`, `install_raspberry_pi.sh`
    - `configs/` (`0.023 MB`): `pi4_deployment.json`, `gesture_vocabulary.json`, `gaze_model_registry.json`, `default.json`
    - `assets/pictograms/` (`0.021 MB`): 10 local PNG UI pictograms + `LICENSE.md`
    - Root files (`0.002 MB`): `main.py`, `requirements_pi.txt`
  - **Strictly Excluded:** `data/`, `.venv/`, `.git/`, `exports/`, `models/gaze_net_exp/`, `models/gaze_net_v3/`, `models/hand_v3/`, `models/gaze_net/mobilenetv3_full/`, `models/gaze/backups/`.

### Staging Command for Raspberry Pi Transfer
```bash
.venv/bin/python scripts/package_pi_deployment.py --out-dir /tmp/nrl_argus_pi4_bundle --overwrite
```
Then copy `/tmp/nrl_argus_pi4_bundle` onto the Raspberry Pi 4B and run:
```bash
bash scripts/install_raspberry_pi.sh
```

---

## 2. Mode Separation & Bounded-Thread Laptop CPU Benchmarks (`threads = 1, 2, 4`)

`scripts/run_argus.py` separates neural execution by mode so heavy face/gaze and hand inference do NOT run needlessly together during Focus4 / Communication operation (or under `--communication-only`), while camera acquisition runs on the bounded asynchronous `LatestFrameSlot` (`buffer_size=1`, `640x480` MJPG).

| CPU Thread Setting | Communication Mode (`Face + DS-CNN ONNX FP32`) | Raw DS-CNN ONNX Only | Mobility Mode (`Hand + V2 104D MLP FP32`) |
| :---: | :---: | :---: | :---: |
| `threads=1` | `5.97 ms` (`167.4 est laptop FPS`) | `1.957 ms` | `36.48 ms` (`27.4 est laptop FPS`) |
| **`threads=2` (Pi4 Default)** | **`5.80 ms` (`172.3 est laptop FPS`)** | `1.800 ms` | **`33.76 ms` (`29.6 est laptop FPS`)** |
| `threads=4` | `6.34 ms` (`157.8 est laptop FPS`) | `1.423 ms` | `34.69 ms` (`28.8 est laptop FPS`) |

- **Key Takeaway:** `threads=2` gives the best end-to-end MediaPipe + ONNX throughput balance while leaving 2 ARM Cortex-A72 cores free for camera USB I/O, OpenCV UI rendering (`15 Hz`), Flask/HTTP ARGUS Care polling (`2 Hz`), and OS thermals (`configs/pi4_deployment.json`).
- **Memory Overhead:** Benchmark peak process RSS `574.32 MB` with MediaPipe Face + Hand + ONNX + PyTorch loaded simultaneously in one process (~`14%` of 4 GB Pi RAM; standalone Communication or Mobility single-pipeline RSS is lower).

---

## 3. Baseline FP32 vs Experimental INT8 Quantization Audit

- **Gaze Baseline Kept as FP32 ONNX (`CPUExecutionProvider`):** `argus_gazenet_best.onnx` (`420 KB`) runs in `1.80 ms` at `threads=2` with exact parity (`3.58e-7` rad vs PyTorch). Experimental dynamic INT8 for GazeNet/ONNX requires `onnx` + QDQ calibration verification and is NOT promoted.
- **Hand V2 FP32 vs Dynamic INT8 (`models/hand_v2/hand_mlp_v2_selected.pt`):**
  - Params: `22,151` (`86.53 KB` FP32 state dict)
  - Laptop `threads=2` single-sample latency: **FP32 `0.0994 ms`** vs **INT8 `0.2611 ms`** (dynamic int8 Linear packing overhead makes this tiny MLP slower on x86!), `argmax_agreement = 0.9844`, `max_logit_abs_diff = 0.026172`.
  - **Decision:** Keep FP32 for both `Hand V2` and `DS-CNN ONNX` as the production baseline.

---

## 4. Raspberry Pi 4B On-Device Verification Checklist (Pending Hardware Bench)

1. Verify `uname -m == aarch64` and Python `3.11–3.13` (`scripts/install_raspberry_pi.sh`).
2. Confirm `v4l2-ctl --list-formats-ext` MJPG `640x480@30fps` USB webcam stream without USB bandwidth drops.
3. Monitor `vcgencmd measure_temp` and `vcgencmd get_throttled` during a 15-minute run (`--profile pi`) to ensure CPU temperature stays `< 75°C` with zero `0x50000` throttling.
4. Measure actual on-device `--headless` vs display FPS (`>= 15 FPS` target) via `scripts/benchmark_pi_performance.py --config configs/pi4_deployment.json`.
