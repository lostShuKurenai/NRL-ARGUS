# P16 Gaze Research Report

**Timestamp:** `2026-12-08T16:18+05:30`
**Scope:** Preserved DS-CNN ONNX / MobileNetV3 ONNX audit, vertical gaze error mitigation, and GazeNet V4 Colab workflow (`exports/ARGUS_GazeNet_V4_Colab.zip`).

---

## 1. Preserved Baseline Models (`configs/gaze_model_registry.json` — `7/7` Ready)

| Model Slot | Path | Size | SHA-256 (Prefix) | Measured Local CPU (2 threads) | Historical MPIIFaceGaze Held-Out |
| --- | --- | ---: | --- | ---: | --- |
| `gazenet_ds_cnn_onnx` (Primary) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `420,446 B` | `78fe9393` | `1.533 ms` | `5.1002°` (Colab test) |
| `gazenet_mobilenetv3_onnx` (Alt) | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | `4,251,248 B` | `31a4ce68` | `2.390 ms` | `6.652°` (Colab test) |

- Preprocessing contract (`RGB / 255.0`, ImageNet mean/std, `64x96` dual eye crops, `8D` face geometry, zero gamma/CLAHE distortion) is strictly preserved.
- `gazenet_ds_cnn_onnx` remains the primary deployment model (`~10x` smaller, faster CPU latency, lower RAM).

## 2. GazeNet V4 Colab Training Package (`exports/ARGUS_GazeNet_V4_Colab.zip`)

- Upgraded `ARGUS_GazeNet_V4_Colab.ipynb` to the full **18-step reproducible Colab GPU workflow** (Drive mount -> env setup -> GPU verify -> dataset integrity -> preprocessing check -> participant split verify -> config -> smoke check -> V4 training -> validation -> held-out eval -> error analysis -> ONNX export -> parity -> CPU latency -> Drive persistence -> report -> deployment packaging).
- Architecture (`205,960` params): shared dual-eye DS-CNN encoder, `DualEyeAttentionFusion`, head-pose prior + residual gaze prediction, aleatoric log-variance head, photometric/blur/upper-eyelid occlusion augmentation, participant-balanced sampling, and pitch-weighted geodesic + NLL + SmoothL1 + optional teacher distillation loss.
- Local bounded CPU `--smoke-test` passed (`loss=0.2849`); full MPIIFaceGaze training was intentionally NOT launched on the 8 GB laptop CPU and awaits Colab GPU execution (`docs/P16_COLAB_TRAINING_GUIDE.md`).

## 3. Target & Limitation Accounting

- Recorded live personalized calibration (`p001` 16-pt DS-CNN ONNX): `0.1170` combined RMSE (`H=0.0850`, `V=0.0804`), `100%` quadrant & horizontal accuracy.
- The `< 4°` universal angular error and `<= 0.070` continuous normalized RMSE targets remain **unachieved / pending** live multi-user testing and Colab V4 GPU training; `focus4`, `horizontal2`, and `paginated9` remain the recommended accessible layouts.
