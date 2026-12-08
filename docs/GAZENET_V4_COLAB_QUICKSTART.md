# ARGUS-GazeNet V4 — Google Colab T4 GPU Quickstart Guide

> **Policy Reminder:** Do **not** launch expensive full MPIIFaceGaze training on the local laptop CPU. Run full V4 training in Google Colab (T4 / L4 GPU) and keep the preserved baseline at `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` untouched.

---

## 1. Archive & Exact Notebook Filename

- **Archive to Upload:** `exports/ARGUS_GazeNet_V4_Colab.zip`
- **Archive SHA-256:** `751225f9fdea8097b2c64b003149c158a3c091437542c042f2d160952d8cc2a2`
- **Exact Notebook Filename Inside Archive:** **`ARGUS_GazeNet_V4_Colab.ipynb`** (`37` total cells: `18` code cells, `19` Markdown cells)
- **Accompanying Modules Inside Archive:** `argus_gazenet_v4.py`, `train_colab_v4.py`, `README_COLAB_V4.md`, `MANIFEST_V4.json`

---

## 2. Recommended Google Drive Directory Structure

Mount Google Drive at `/content/drive` and stage files as:

```text
/content/drive/MyDrive/
├── mpii_prepared.npz               # Preprocessed MPIIFaceGaze NPZ (p00, p01, p10 test split strictly preserved)
├── ARGUS_GazeNet_V4_Colab.zip      # Uploaded archive from exports/ARGUS_GazeNet_V4_Colab.zip
└── argus_v4_export/                # Output folder persisted back to Drive after training
    ├── argus_gazenet_v4_best.pt
    ├── argus_gazenet_v4_best.onnx
    └── manifest_sha256.json
```

---

## 3. Colab Runtime & Cell-by-Cell Execution Steps (`T4 GPU`)

In Colab: **Runtime -> Change runtime type -> T4 GPU** (or L4), unpack `ARGUS_GazeNet_V4_Colab.zip` into `/content/`, open `ARGUS_GazeNet_V4_Colab.ipynb`, and run the 18 code cells in order:

1. **Drive Mount (Cell 2):**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **Dependency Install (Cell 4):**
   ```python
   !pip install -q torch onnx onnxscript onnxruntime numpy
   ```
3. **GPU & Dataset Preparation Checks (Cells 6, 8, 10, 12):**
   - `!nvidia-smi` verifies T4 GPU availability.
   - Verifies `/content/drive/MyDrive/mpii_prepared.npz` exists, inspects `left_eye_train`, `right_eye_train`, `face_geom_train`, `yaw_pitch_train`, and confirms held-out test participants (`p00`, `p01`, `p10`) remain strictly disjoint from training.
4. **Bounded Smoke Check (Cell 16):**
   ```bash
   !python train_colab_v4.py --smoke-test --out-dir /content/v4_smoke
   ```
5. **Full V4 GPU Training Command (Cell 18):**
   ```bash
   !python train_colab_v4.py --npz /content/drive/MyDrive/mpii_prepared.npz --epochs 30 --out-dir /content/argus_v4_export
   ```
   *(Optional teacher distillation: pass `--teacher-pt <v1_teacher.pt>`.)*
6. **Held-Out Participant Evaluation & Horizontal vs Vertical Analysis (Cells 20, 22, 24):**
   - Inspects `/content/argus_v4_export/manifest_sha256.json`, loads `/content/argus_v4_export/argus_gazenet_v4_best.onnx` in ONNX Runtime (`inputs: ['left_eye', 'right_eye', 'geometry']`, `output: ['gaze']`), and evaluates held-out `p00/p01/p10` horizontal yaw vs vertical pitch error before promoting.
7. **ONNX Numerical Parity & CPU Benchmark (Cells 26, 28, 30):**
   - Verifies PyTorch `ARGUSGazeNetV4` vs exported ONNX equivalence and measures CPU inference speed.
8. **Checkpoint Recovery & Drive Export Procedure (Cells 32, 36):**
   - Copies `/content/argus_v4_export/` cleanly to `/content/drive/MyDrive/argus_v4_export/`.
   - Packages `/content/argus_v4_export/argus_v4_release.zip` containing `argus_gazenet_v4_best.pt`, `argus_gazenet_v4_best.onnx`, and `manifest_sha256.json`.
   - If Colab disconnects mid-run, resume from the latest saved `/content/argus_v4_export/argus_gazenet_v4_best.pt` copied to Drive.

---

## 4. Safe Local Promotion After Download

- Place downloaded artifacts into an experimental folder (e.g. `models/gaze_net_v4_exp/`). **Never overwrite** `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`.
- Re-calibrate per participant/viewport via `[C]` so new Calibration V4 profiles remain isolated by checkpoint SHA-256.
