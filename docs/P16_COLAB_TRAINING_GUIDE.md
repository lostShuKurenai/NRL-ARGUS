# P16 Google Colab Training Guide (`exports/ARGUS_GazeNet_V4_Colab.zip`)

**Important:** Do NOT run full MPIIFaceGaze training on the 8 GB RAM laptop CPU. Use Google Colab with an NVIDIA GPU (T4/L4).

---

## 1. Exact Colab Steps (18-Cell Notebook)

1. Upload `exports/ARGUS_GazeNet_V4_Colab.zip` to Google Drive or Colab `/content/`.
2. Unzip in Colab:
   ```bash
   !unzip -q ARGUS_GazeNet_V4_Colab.zip -d /content/argus_v4
   %cd /content/argus_v4
   ```
3. Open `ARGUS_GazeNet_V4_Colab.ipynb` (contains all 18 structured cells):
   - Cell 1: Mount Google Drive (`/content/drive`).
   - Cell 2: Install `torch onnx onnxscript onnxruntime numpy`.
   - Cell 3: Verify GPU (`!nvidia-smi` & `torch.cuda.is_available()`).
   - Cell 4: Verify preprocessed `mpii_prepared.npz` (`~37,660` samples, 15 participants).
   - Cell 5: Verify tensor shapes `(N, 64, 96, 3)` and geometry `(N, 8)`.
   - Cell 6: Verify participant-disjoint `train` / `val` / `test` (`p00`, `p01`, `p10`) counts.
   - Cell 7: Inspect `ARGUSGazeNetV4Config`.
   - Cell 8: Run bounded smoke check (`!python train_colab_v4.py --smoke-test --out-dir /content/v4_smoke`).
   - Cell 9: Train V4 (`!python train_colab_v4.py --npz /content/drive/MyDrive/mpii_prepared.npz --epochs 30 --out-dir /content/argus_v4_export`).
   - Cells 10–15: Validate best checkpoint, run held-out evaluation, inspect H/V error breakdown, verify ONNX export (`['left_eye','right_eye','geometry'] -> ['gaze']`), verify numerical parity, and benchmark CPU ONNX latency.
   - Cells 16–18: Copy artifacts + `manifest_sha256.json` to Drive and package `argus_v4_release.zip`.

## 2. Safe Local Import & Promotion Gate

- Do NOT replace `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` unless the trained V4 model achieves lower held-out angular error (`< 5.1002°`, ideally `< 4.0°`), lower vertical error, verified ONNX parity (`< 1e-5` rad), and acceptable Ryzen 5 / Pi 4B CPU latency (`<= 2.5 ms`).
