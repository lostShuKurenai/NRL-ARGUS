# Third-Party Notices & Attributions — NRL_ARGUS

This repository bundles **no proprietary, non-commercial dataset images, raw participant landmarks, or restricted `.pt`/`.onnx` model binaries** in Git history. Below is the attribution notice for dependencies and referenced assets used at runtime or in research workflows.

---

## 1. Python & Computer Vision Runtime Libraries

| Package | Version Context | License | Upstream / Notice |
| :--- | :--- | :--- | :--- |
| **MediaPipe** (`mediapipe`) | `1.3.0` (dev) / `>=0.10.30` (Pi) | **Apache License 2.0** | Google LLC (`https://github.com/google-ai-edge/mediapipe`) |
| **OpenCV Contrib Python** (`opencv-contrib-python`) | `4.14.0.94` (dev) / bundled with `mediapipe` | **Apache License 2.0** | OpenCV Contributors (`https://opencv.org`) |
| **ONNX Runtime** (`onnxruntime`) | `1.32.0` (dev) / `>=1.18.0` (Pi) | **MIT License** | Microsoft Corporation (`https://onnxruntime.ai`) |
| **PyTorch** (`torch`) | `2.15.0+cpu` (dev) / `>=2.5.0` (Pi) | **BSD-3-Clause / Apache-2.0 / MIT / BSL-1.0** | PyTorch Contributors (`https://pytorch.org`) |
| **NumPy** (`numpy`) | `2.5.5` (dev) / `>=2.0,<3.0` (Pi) | **BSD-3-Clause** | NumPy Developers (`https://numpy.org`) |
| **Pillow** (`pillow`) | `13.0.0` (dev) / `>=10.0.0` (Pi) | **MIT-CMU** | Python Pillow Contributors (`https://python-pillow.org`) |
| **sounddevice** (`sounddevice`, optional TTS audio) | `0.5.6` | **MIT License** | `https://github.com/spatialaudio/python-sounddevice/` |
| **paho-mqtt** (optional IoT transport) | `>=1.6.1` | **EPL-2.0 / EDL-1.0** | Eclipse Paho (`https://eclipse.dev/paho/`) |
| **pyserial** (optional ESP32 contract) | `>=3.5` | **BSD-3-Clause** | `https://github.com/pyserial/pyserial` |
| **qrcode** (optional terminal QR URLs) | `>=7.4` | **BSD-3-Clause** | `https://github.com/lincolnloop/python-qrcode` |

---

## 2. Official MediaPipe Tasks Model Bundles (Apache-2.0, Downloaded On Demand)

Provisioned automatically via `python scripts/setup_models.py --download`:

- `models/eye/face_landmarker.task` — Google MediaPipe Face Landmarker float16 v1 (**Apache-2.0**, Copyright Google LLC)
  Source: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- `models/hand/hand_landmarker.task` — Google MediaPipe Hand Landmarker float16 v1 (**Apache-2.0**, Copyright Google LLC)
  Source: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`

---

## 3. Referenced Optional Weights & Datasets (Not Committed to Git)

- **MobileGaze (`yakhyo/gaze-estimation`):** Adapter code (`src/gaze/mobilegaze.py`) and optional release weights follow the upstream **MIT License** (`https://github.com/yakhyo/gaze-estimation`).
- **MPIIFaceGaze (Max Planck Institute for Informatics):** **CC BY-NC-SA 4.0** (non-commercial scientific purposes only). See `docs/DATASET_LICENSES.md` and `docs/MODEL_LICENSES.md`.
- **NRL_ARGUS UI Pictograms (`assets/pictograms/*.png`):** Original programmatically generated vector-style icons created for NRL_ARGUS (`assets/pictograms/LICENSE.md`).
