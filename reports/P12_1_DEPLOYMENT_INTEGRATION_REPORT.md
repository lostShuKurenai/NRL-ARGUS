# NRL_ARGUS — P12.1 Full GPU Model Import & Integration Report

- **Generated:** 2026-12-07
- **Source Bundle:** `~/Downloads/ARGUS_GazeNet_Deployment_V1.zip` (`8,996,462` bytes, SHA-256 `0b254edc12e165f326621528f459688698f183aa954cdc4b0ee46110c4941afa`, release `GazeNet_Full_V1`)
- **Host Environment Tested:** Arch Linux (`Linux-7.2.11-arch1-1-x86_64-with-glibc2.44`), AMD Ryzen 5 5500U (`12` logical CPUs), Python `3.14.8`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `onnxruntime==1.32.0`, `mediapipe==1.3.0`, `opencv-contrib-python==4.14.0.94`
- **Physical Motor Hardware Safety:** `STOP` strictly enforced (`DryRunMotorDriver`, `hardware_enabled=False`)

---

## 1. Bundle Integrity & Security Verification

- `manifest_sha256.json`: **16 / 16 entries SHA-256 and byte-length verified (`verified=True`)**.
- Path traversal (`..`, absolute `/`, backslashes) and unsafe extensions (`.pkl`, `.pickle`, `.so`, `.dll`, `.exe`, `.sh`) are rejected before writing into project directories.
- Archived Colab bundle metadata & reports non-destructively to `models/gaze_net/v1_deployment_reports/` (`deployment_metadata.json`, `manifest_sha256.json`, `reports/`).
- Preserved all prior local artifacts untouched:
  - Stage B DS-CNN: `models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt`
  - Hand V2: `models/hand_v2/hand_mlp_v2_selected.pt`
  - Legacy geometric profile & backups: `models/gaze/gaze_calibration.json`, `models/gaze/backups/`

---

## 2. Imported Checkpoints, Hashes & Research Roles

| Registry ID | Format / Runtime Backend | Staged Path | SHA-256 | Params | Research Status |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `gazenet_ds_cnn_full` | PyTorch (`weights_only=True`) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.pt` | `ca5ed765deafb87292216be43ad6e4d57320a08cf8e4131a5d6aa579142e1e04` | 97,146 | Provisional embedded engineering candidate |
| `gazenet_ds_cnn_onnx` | ONNX (`CPUExecutionProvider`) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` | 97,146 | Provisional embedded ONNX candidate |
| `gazenet_mobilenetv3_full` | PyTorch (`weights_only=True`) | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt` | `a9057b8368ce6523d356b0419512eba1d05891faaf5c73a50b03bbc76af10cd1` | 1,048,162 | **Original validation-selected research candidate (preserved)** |
| `gazenet_mobilenetv3_onnx` | ONNX (`CPUExecutionProvider`) | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | `31a4ce686f6f7111a0721884fc5bad2a5c1fbb2da44ba0bd9521e9340a6d9dc7` | 1,048,162 | Validation-selected research ONNX variant |
| `gazenet_ds_cnn_stage_b` | PyTorch (`weights_only=True`) | `models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt` | `31aa1ad483d213f38d38f47b41e37ea53f892e8b1653ab605b05b3e10be9ae77` | 97,146 | Prior Stage B baseline |
| `geometric_canthal_v3` | Geometric fallback | `models/gaze/gaze_calibration.json` | `f5de74c92cee1c08031bdf3a2efd3bd448e31d286d0908a53002e2954b934826` | — | Calibrationless / fallback baseline |
| `hybrid_gaze_v2` | Experimental ensemble | Composite (DS-CNN + MobileNetV3 + Geometric) | — | — | **Experimental — NOT promoted** |

`GazeModelRegistry().audit_all()` reports **`7 / 7` valid/ready models** (`READY_IMPORTED`, `READY_STAGE_B`, `READY_BASELINE`, `EXPERIMENTAL_NOT_PROMOTED`).

---

## 3. Architecture, Preprocessing & ONNX Schema Audit

- **Input Preprocessing:** `64x96` RGB eye patches scaled `1/255.0` with ImageNet normalization `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` (`preprocess_eye_crop`).
- **Right-Eye Mirroring:** Applied internally via `torch.flip(right_eye, dims=[-1])` inside `ARGUSGazeNet.forward` and baked into both ONNX graphs (no external double-flip).
- **Geometry Feature Order (8D):** `[head_yaw_rad, head_pitch_rad, head_roll_rad, face_cx_eye4, face_cy_eye4, inter_ocular_norm, left_eye_width_norm, right_eye_width_norm]`, anchored to 4 eye corners.
- **Head Pose Convention:** MediaPipe GL pose conjugated to MPIIFaceGaze OpenCV pose (`-yaw, +pitch, -roll`) in `GazeInferenceEngine.predict`. Outputs are `(yaw_rad, pitch_rad)` in radians.
- **ONNX Schema Resolution (`resolve_onnx_gazenet_io_names`):** Colab's ONNX export uses static batch `1`, input names `['left_eye', 'right_eye', 'geometry']`, and output `['gaze']`, whereas prior local ONNX tools expected `'face_geom'` / `'yaw_pitch_rad'`. `src/gaze/importer.py` and `src/gaze/inference.py` now support both conventions cleanly while strictly enforcing `CPUExecutionProvider` and PyTorch parity `< 1e-4` rad before activating any ONNX backend.

---

## 4. Genuine MPIIFaceGaze Validation-Subset Parity (`p04` + `p11` Only)

> Note: Evaluated on `160` validation-participant frames (`p04`, `p11` from `/home/dipesh/Downloads/MPIIFaceGaze.zip`); test participants (`p00`, `p01`, `p10`) remain untouched and no retraining/tuning was performed.

| Model | PyTorch Mean Err (°) | ONNX Mean Err (°) | Max Abs Diff (rad) | Max Ang Diff (°) | Parity `< 1e-4` rad |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `ds_cnn_full` (ann crops, n=160) | 4.0548° | 4.0548° | 3.58e-07 | 0.000021° | PASS |
| `mobilenetv3_full` (ann crops, n=160) | 4.2396° | 4.2396° | 1.13e-06 | 0.000076° | PASS |

**Full Live Pipeline (`MediaPipeFaceLandmarker` -> `GazeInferenceEngine`, n=154 valid frames):**
- `gazenet_ds_cnn_full`: `6.0111°`
- `gazenet_ds_cnn_onnx`: `6.0111°`
- `gazenet_mobilenetv3_full`: `5.1685°`
- `gazenet_mobilenetv3_onnx`: `5.1684°`
- `hybrid_gaze_v2`: `5.5238°`
- `geometric`: `20.3679°`

---

## 5. Ryzen 5 5500U CPU Benchmarks (`reports/P12_1_BACKEND_BENCHMARK.json`)

> Measured in isolated subprocesses per `(backend, threads)` over a `30 FPS` paced `OpenCVCamera` + `LatestFrameSlot` + `MediaPipeFaceLandmarker` + `GazeInferenceEngine` pipeline on cached `640x480` MPIIFaceGaze frames (`45` measured frames after `5` warmup). **Local host laptop CPU results only — NOT Raspberry Pi 4B hardware measurements.**

| Backend | Threads | Model Mean (ms) | E2E Mean (ms) | E2E P95 (ms) | E2E Cap FPS | Source FPS Achieved | Dropped Stale Frames | CPU % (1-core equiv) | RSS (MB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gazenet_ds_cnn_full` | 2 | 8.442 | 32.808 | 34.744 | 30.48 | 30.04 | 0 | 181.8% | 426.57 |
| `gazenet_ds_cnn_onnx` | 2 | 1.721 | 24.610 | 26.818 | 40.63 | 30.20 | 0 | 189.0% | 460.88 |
| `gazenet_mobilenetv3_full` | 2 | 13.317 | 36.494 | 40.583 | 27.40 | 27.39 | 4 | 188.1% | 524.56 |
| `gazenet_mobilenetv3_onnx` | 2 | 1.847 | 25.181 | 26.421 | 39.71 | 30.05 | 0 | 190.8% | 562.72 |
| `hybrid_gaze_v2` | 2 | 24.268 | 48.321 | 55.603 | 20.69 | 20.69 | 19 | 192.3% | 529.73 |
| `gazenet_ds_cnn_full` | 4 | 5.613 | 23.889 | 25.391 | 41.86 | 30.17 | 0 | 246.4% | 426.56 |
| `gazenet_ds_cnn_onnx` | 4 | 1.044 | 26.569 | 31.535 | 37.64 | 30.22 | 0 | 422.7% | 460.54 |
| `gazenet_mobilenetv3_full` | 4 | 14.059 | 41.622 | 46.839 | 24.03 | 24.02 | 11 | 363.2% | 522.77 |
| `gazenet_mobilenetv3_onnx` | 4 | 1.917 | 28.043 | 33.324 | 35.66 | 30.00 | 0 | 423.5% | 562.46 |
| `hybrid_gaze_v2` | 4 | 20.093 | 43.170 | 46.610 | 23.16 | 23.16 | 13 | 370.5% | 525.50 |

---

## 6. Calibration Gating, Hybrid Policy & Verification Results

- **Fresh Backend-Specific Calibration Required:** `run_argus.py` and `run_eye_diagnostic.py` store per-backend screen calibrations (`screen_calibration_path_for_backend(backend)`) and keep gaze request dwell selection blocked until valid backend-specific calibration completes (`loaded_screen_cal` verified).
- **No Silent Fallback:** Failing or parity-mismatched backends refuse to start unless `--allow-geometric-fallback` is passed; explicit fallback surfaces warnings both to console and HUD/Caregiver feedback.
- **Automated Regression & QA Suites:**
  - `.venv/bin/python -m compileall -q src scripts tests main.py` -> **PASS**
  - `.venv/bin/python -m unittest discover -s tests -v` -> **Ran 130 tests in 55.894s — OK** (includes manifest hash tamper rejection, unsafe path rejection, ONNX parity-mismatch refusal, injectable frame-loop verification for `gazenet_ds_cnn_full`, `gazenet_ds_cnn_onnx`, `gazenet_mobilenetv3_full`, `gazenet_mobilenetv3_onnx`, `hybrid_gaze_v2`, fallback behavior, and rollback)
  - `.venv/bin/python scripts/run_p12_benchmark_and_qa.py` -> **PASS** (`0` unhandled exceptions, `0` STOP invariant violations across 1000 stress steps)
  - All advertised CLI entrypoints verified end-to-end (including `--demo` 7-stage verification for `ARGUS Assist` + `ARGUS Care` LAN auth + `Hand V2` simulator + closed-fist E-STOP).

---

## 7. Verified CLI Launch Commands

- **DS-CNN PyTorch Eye Lab:**
  ```bash
  .venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_full --threads 4
  ```
- **DS-CNN ONNX Eye Lab:**
  ```bash
  .venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --threads 4
  ```
- **MobileNetV3 PyTorch Eye Lab:**
  ```bash
  .venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_mobilenetv3_full --threads 4
  ```
- **MobileNetV3 ONNX Eye Lab:**
  ```bash
  .venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_mobilenetv3_onnx --threads 4
  ```
- **Experimental Hybrid Eye Lab (`EXPERIMENTAL_NOT_PROMOTED`):**
  ```bash
  .venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend hybrid_gaze_v2 --threads 4
  ```
- **Complete ARGUS Application with LAN Smartphone Dashboard:**
  ```bash
  .venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --lan
  ```
- **Raspberry Pi Deployment Profile:**
  ```bash
  .venv/bin/python scripts/run_argus.py --profile pi --gaze-backend gazenet_ds_cnn_onnx
  ```
  *(or lightweight standalone Pi runner: `.venv/bin/python scripts/run_pi_deployment.py --gaze-backend gazenet_ds_cnn_onnx`)*

---

## 8. Rollback Instructions & Remaining Limitations

- **Registry Rollback:**
  ```bash
  .venv/bin/python -c "from src.gaze.model_registry import GazeModelRegistry; r = GazeModelRegistry(); print(r.rollback())"
  ```
  Or select any prior baseline explicitly via `--gaze-backend geometric` or `--gaze-backend gazenet_ds_cnn` (Stage B). Imported checkpoints live solely under `models/gaze_net/{ds_cnn_full,mobilenetv3_full,v1_deployment_reports}` so baseline directories remain intact.
- **Remaining Limitations:**
  1. Live webcam desktop human `[C]` calibration with each newly imported backend has not been captured in this headless verification session.
  2. Physical Raspberry Pi 4 Model B (`aarch64`) + ESP32 bench latency and thermals have not yet been measured on target hardware (benchmark data above reflects Ryzen 5 5500U only).
  3. `hybrid_gaze_v2` drops `13`–`19` stale frames at `30 FPS` on CPU and remains unpromoted (`EXPERIMENTAL_NOT_PROMOTED`).
  4. Optional `qrcode` package is not installed, so LAN pairing prints the dashboard URL and token directly to terminal without ASCII QR graphics.
