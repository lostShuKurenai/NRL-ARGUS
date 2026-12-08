# P21 AI Model Integrity & Performance Benchmark Report

**Host CPU:** AMD Ryzen 5 5500U (`x86_64`, CPU threads pinned to `2`)  
**Script:** `scripts/benchmark_p21_ai.py --iterations 120 --warmup 10`  
**Important Scope Note:** All timings below are `x86_64` laptop CPU measurements. Physical Raspberry Pi 4B (`aarch64`) live FPS/latency remains unmeasured until Pi hardware access.

---

## 1. Preserved Model Integrity (SHA-256 Verified Untouched)

| Artifact | Size (Bytes) | Verified SHA-256 | Registry / Status |
| :--- | ---: | :--- | :--- |
| **DS-CNN Gaze ONNX** (`models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`) | `420,446` | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` | Primary runtime (`gazenet_ds_cnn_onnx`), `7/7` registry models present |
| **Hand V2 104D MLP** (`models/hand_v2/hand_mlp_v2_selected.pt`) | `95,721` | `0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b` | Primary Hand V2 checkpoint preserved untouched |

---

## 2. Cold Startup & Warm Latency (`120` Iterations, `10` Warmup, `2` CPU Threads)

| Measurement Component | Cold Startup (ms) | Mean (ms) | Median (ms) | P95 (ms) | Min / Max (ms) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **DS-CNN Gaze ONNX (Model Only)** (`CPUExecutionProvider`) | `26.52` | `1.6389` | `1.5869` | `1.9121` | `1.5051` / `2.0432` |
| **GazeInferenceEngine (`gazenet_ds_cnn_onnx`) Init** | `199.72` | — | — | — | — |
| **Hand V2 MLP (Model Only)** (`PyTorch CPU`) | `5.88` | `0.1082` | `0.1033` | `0.1374` | `0.1008` / `0.1905` |
| **Hand V2 Full `104D` Feature Extraction + Standardization + MLP** | — | `1.3076` | `1.2592` | `1.5012` | `1.2153` / `1.8863` |
| **CentralApplicationController Pipeline Step** (Communication + Safety + Sim) | — | `0.0906` | `0.0838` | `0.1136` | `0.0789` / `0.2850` |

- **Peak Process RSS:** `431.95 MB` (current `432.65 MB` at benchmark completion; tight loop CPU utilization `197.56%` across `2` intra-op threads).
- **Physical Motor Command Output:** `"STOP"`.

---

## 3. Colab V4 Archive Verification (`exports/ARGUS_GazeNet_V4_Colab.zip`)

- **Zip SHA-256:** `751225f9fdea8097b2c64b003149c158a3c091437542c042f2d160952d8cc2a2` (`8.2 KB`).
- **Manifest Integrity (`MANIFEST_V4.json`):** `4/4` files matched SHA-256 (`argus_gazenet_v4.py`, `train_colab_v4.py`, `ARGUS_GazeNet_V4_Colab.ipynb`, `README_COLAB_V4.md`).
- **Notebook Structure:** `37` total cells (`18` code cells, `19` markdown cells), AST syntax verified cleanly across Python scripts and notebook code cells.
- **Local Smoke Check (`python train_colab_v4.py --smoke-test`):** Passed (`smoke_ok: true`, `params: 205960`, `loss: 0.2912`, `onnx_exported: false` locally due to absent optional `onnx` package in laptop `.venv`).
- **Execution Guide:** Created at `docs/P22_GAZENET_V4_COLAB_EXECUTION_GUIDE.md`.
