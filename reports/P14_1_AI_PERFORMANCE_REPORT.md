# NRL_ARGUS P14.1 — AI Model & Real Live Calibration Performance Audit

**Date:** `2026-12-08`
**Audit Policy:** Strictly separates measured live/offline results from controlled synthetic checks and pending field trials. No CPU full-dataset retraining performed on laptop.

---

## 1. Gaze Model Registry Status (`GazeModelRegistry.audit_all()`)

- **Total Models Indexed:** `7 / 7 READY` (`schema_version: argus_gaze_model_registry_v1`, default conservative entry: `geometric_canthal_v3`).
- **`gazenet_ds_cnn_onnx`** (`models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`, `97,146` params, `SHA-256 78fe9393...`): Colab MPIIFaceGaze test `5.1002°`, local PT/ONNX parity `1e-7` max diff (`parity_passed=True`), laptop Ryzen 5 `1.80 ms` ONNX (`threads=2`).
- **`gazenet_mobilenetv3_onnx`** (`models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx`, `1,048,162` params): Colab test `6.652°`, parity `1.13e-6` rad; heavier RAM footprint than DS-CNN ONNX.
- **Stage B DS-CNN (`gazenet_ds_cnn_stage_b`)**, **Bounded GazeNet V3 (`gazenet_v3`)**, and **`hybrid_gaze_v2`**: Preserved cleanly; experimental backends remain isolated from default promotion.
- **GazeNet V4 Colab Package (`exports/ARGUS_GazeNet_V4_Colab.zip`):** Preserved & verified (Dual-Eye Multihead Attention, head-pose prior residual fusion, aleatoric uncertainty, participant-balanced sampler, photometric + blur + partial eyelid occlusion augmentations, frozen teacher distillation, MPIIFaceGaze `p00/p01/p10` test split preservation).

---

## 2. Live User 16-Point Calibration Evidence (Before vs After P14 Simplification Fix)

Inspecting saved calibration profiles in `models/gaze/` from real live sessions (prior session baseline vs `2026-12-08T03:47:05Z` post-P14 registry profile):

| Metric | P13.1 Baseline Live Run (Reported) | Live `registry/p001/...1200x900.json` (`2026-12-08T03:47:05Z`) | Change |
| :--- | :--- | :--- | :--- |
| **Gaze Backend** | `gazenet_ds_cnn_onnx` | `gazenet_ds_cnn_onnx` | Same model |
| **Selected Calibrator** | `learned_calibration_layer` (overfit) | `linear_ridge` (`alpha=0.05`, `7D` features) | Simpler linear model |
| **Combined Screen RMSE** | `0.2532` | **`0.1170`** (`3.329°`, `125.1 px`) | **`-53.8%`** |
| **Horizontal RMSE** | `0.1209` | **`0.0850`** | **`-29.7%`** |
| **Vertical RMSE** | `0.2224` | **`0.0804`** | **`-63.9%`** |
| **4-Quadrant / Horizontal Accuracy** | Failed (`DIAGNOSTIC_ONLY`) | **`100%` Quadrant (`DISCRETE_4_QUADRANT`), `100%` Horizontal** | Unlocked safely |

### Observed Remaining Optimization Opportunity
- In the live `linear_ridge` weights matrix (`2026-12-08T03:47:05Z`), `head_roll` (`feat[6]`, std `0.0386 rad`) absorbed a high vertical weight (`-0.1941`) under fixed `alpha=0.05`, contributing to asymmetric right-side validation error (`BOTTOM_LEFT=0.0358` vs `TOP_RIGHT=0.1453`, `BOTTOM_RIGHT=0.1458`) and `valid_sample_ratio=0.6316`.
- Live front-lighting remains critical (`data/raw/diagnostic_*.png` showed low `35–37 / 255` eye ROI luminance with backlighting).
- Achieving overall continuous screen RMSE `<= 0.070` on live hardware requires controlled re-testing with P14.1 fixes under good front lighting.

---

## 3. Hand Recognition & Mobility Models (`Hand V2` vs `Motion V4`)

- **Preserved Default — Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`):** 104D MLP (`22,151` params, `86.53 KB`). Reserved test `20261206_s06` (`n=700`, single participant `p001`): `91.00%` accuracy, `0.9101` macro-F1, `93.0%` `open_palm` recall, `86.0%` `closed_fist` recall, `0.0100` gated false movement rate (`0.0725 ms` CPU).
- **Experimental Opt-In — Motion V4 (`--motion-v4`):** Reserved `s06` (`p001`): `0.0067` false movement (`2/300`), `1.0` STOP safety rate, `0.8275` directional recall. Kept optional behind `--motion-v4` because single-participant directional recall trades `-8.25%` vs V2 (`91.0%` vs `82.75%`) and cross-participant `p002`/`p003` testing has not been collected yet.
- **FP32 vs Dynamic INT8 Verdict:** Keep FP32 (`0.0994 ms` vs INT8 `0.2611 ms` on `Hand V2`; `1.80 ms` on `DS-CNN ONNX`).
