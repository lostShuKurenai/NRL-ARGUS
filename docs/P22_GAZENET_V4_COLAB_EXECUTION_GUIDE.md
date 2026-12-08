# P22 — ARGUS-GazeNet V4 Google Colab GPU Execution Guide

## 1. Archive Integrity & Contents

- **Archive path:** `exports/ARGUS_GazeNet_V4_Colab.zip` (`8.2 KB`)
- **Archive SHA-256:** `751225f9fdea8097b2c64b003149c158a3c091437542c042f2d160952d8cc2a2`
- **Included files (4/4 verified against `MANIFEST_V4.json`):**
  1. `argus_gazenet_v4.py` — `DualEyeAttentionFusion` + head-pose residual fusion V4 architecture
  2. `train_colab_v4.py` — MPIIFaceGaze trainer, `WeightedRandomSampler`, photometric webcam augmentations, PyTorch + ONNX exporter
  3. `ARGUS_GazeNet_V4_Colab.ipynb` — `37` total cells (`18` executable code cells, `19` Markdown cells)
  4. `README_COLAB_V4.md` — concise package instructions
- **Local P21 Smoke Check:** `python train_colab_v4.py --smoke-test` passed (`params: 205960`, `loss: 0.2912`; `onnx_exported: false` locally because `onnx` is omitted from laptop CPU `.venv`, and installed automatically in Colab).

## 2. Step-by-Step Google Colab GPU Execution

1. Open [Google Colab](https://colab.research.google.com/) and switch Runtime -> **T4 GPU** or **L4 GPU**.
2. Upload `exports/ARGUS_GazeNet_V4_Colab.zip` or place it in Google Drive (e.g., `/content/drive/MyDrive/NRL_ARGUS/`).
3. Ensure your preprocessed MPIIFaceGaze archive (`mpii_prepared.npz`) is mounted in Google Drive with strictly preserved held-out test subjects (`p00`, `p01`, `p10`). Do **not** download huge datasets inside the laptop `.venv`.
4. Open `ARGUS_GazeNet_V4_Colab.ipynb` in Colab and execute the 18 code cells sequentially:
   - Unpack `ARGUS_GazeNet_V4_Colab.zip` and verify `MANIFEST_V4.json` SHA-256 checksums.
   - Install `onnx` / `onnxscript` in Colab if exporting ONNX on the cloud VM.
   - Run the bounded smoke test (`python train_colab_v4.py --smoke-test`).
   - Run full V4 GPU training against `mpii_prepared.npz` (with participant-balanced sampling and pitch-weighted heteroscedastic + geodesic loss).
   - Export PyTorch checkpoint + FP32 ONNX (`inputs: ['left_eye', 'right_eye', 'geometry']`, `output: ['gaze']`) and compute SHA-256 hashes.
5. Download the trained ONNX + metadata JSON from Colab back to your workspace under an **experimental** directory (for example `models/gaze_net_v4_exp/`).

## 3. Promotion Rules (Strict Model Preservation)

- **Do NOT overwrite** the verified production baseline at `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` without separate validation approval.
- Register new Colab candidates as experimental entries in `configs/gaze_model_registry.json`, keep calibration profiles isolated by checkpoint SHA-256 (`GazeCalibrationRegistry`), and run offline held-out accuracy (`p00`, `p01`, `p10`) + live 16-pt screen validation before promoting to default runtime.
