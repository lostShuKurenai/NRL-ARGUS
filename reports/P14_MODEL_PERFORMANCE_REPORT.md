# NRL_ARGUS P14 — Model Performance, External Research & GazeNet V4 Report

**Date:** `2026-12-07`
**Safety Invariant:** Physical motor output remains strictly `STOP`. Eyes control communication only; hands control simulated mobility only.

---

## 1. Preserved Pretrained & Baseline Model Inventory

| Backend / Model | Location | Architecture / Size | Verified Offline / Colab Performance | Live / Generalization Status |
| :--- | :--- | :--- | :--- | :--- |
| **`gazenet_ds_cnn_onnx`** (FP32 CPU ONNX baseline) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `97,146` params, `420,446 B` | Colab MPIIFaceGaze val `4.941°` / test `5.1002°`; local PT-vs-ONNX parity `3.58e-7` rad (`0.000021°`) | Ryzen 5 `1.80 ms` ONNX (`5.80 ms` comm-mode E2E); latest 16-pt live Eye Lab run hit `H=0.1209`, `V=0.2224` (`learned_calibration_layer`, fixed in V5) |
| **`gazenet_mobilenetv3_onnx`** | `models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx` | `1,048,162` params, `4,251,248 B` | Colab val `4.8989°` / test `6.652°`; PT-vs-ONNX parity `1.13e-6` rad | ~35–40% higher RAM than DS-CNN ONNX; live webcam calibration pending |
| **`gazenet_ds_cnn`** (Stage B) | `models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt` | `97,146` params | Val `5.3556°` / Test `5.9333°` | Preserved baseline (`DISCRETE_4_QUADRANT` profile) |
| **Hand V2** (`default`) | `models/hand_v2/hand_mlp_v2_selected.pt` | 104D MLP (`22,151` params, `86.53 KB` weights) | Reserved session `s06` (`n=700`, `p001`): `91.00%` acc, `0.9101` macro-F1, `0.0725 ms` CPU inference | Single-participant (`p001`) ONLY; cross-user accuracy unmeasured |
| **Motion V4** (`--motion-v4`) | `src/hand/motion_v4.py` | Hybrid V2 + palm orientation + geometric check | `s06` (`n=700`, `p001`): `0.0067` false movement (`1.0` STOP safety rate, `0.8275` dir recall) | Experimental opt-in; V2 stays default |

---

## 2. Camera Preprocessing Experiment (`reports/P14_CAMERA_QUALITY_REPORT.json`)

Measured directly on genuine webcam diagnostic frames (`data/raw/diagnostic_20261206_10400*.png`, `640x480`) through `MediaPipeFaceLandmarker` + `gazenet_ds_cnn_onnx`:
- Raw eye ROI mean brightness was low (`34.56–36.98 / 255`) with backlighting detected (`"Improve front lighting."`), `eye_span ≈ 41.2–41.5 px`, crop size `74x49` px.
- **Unretrained preprocessing sensitivity (`delta_vs_raw_deg`):**
  - `gamma (0.78)`: shifted DS-CNN ONNX output by **`1.972° – 2.331°`** relative to raw input.
  - `clahe`: shifted DS-CNN ONNX output by **`1.868°+`**.
  - `sharpen`: shifted output by only **`0.015°`**.
- **Policy Applied:** Pretrained DS-CNN / MobileNetV3 checkpoints strictly retain trained raw normalization (`argus_eye_64x96_canthal_v3`). Modified preprocessing tags (`clahe_gamma_sharpen_exp_v1`) automatically invalidate cached profiles in `CalibrationRegistry`.

---

## 3. Calibration V5 & Target Selection Summary (`reports/P14_PERSONALIZED_CALIBRATION_REPORT.json`)

- **Fixed Overfitting Bug:** `compare_screen_calibrators()` now uses simplicity tie-breaking and prevents the 466-parameter `LearnedScreenCalibrationLayer` from being selected unless it beats simpler Ridge models (`linear_ridge`, `independent_xy_ridge`, `robust_regression`, `ridge_regression`, `residual_personalization`) by `>= 0.015` normalized RMSE on out-of-grid validation.
- **Controlled Synthetic Validation (NOT live human webcam accuracy):**
  - On controlled 9/16/25-pt V5 evaluation (`val_xy = INDEPENDENT_VALIDATION_TARGETS`), `linear_ridge` / `independent_xy_ridge` (`0.0147`–`0.0180` RMSE) and `residual_personalization` (`0.0133` on 25-pt) generalized better than `learned_calibration_layer` (`0.0348`).
  - **Quick 5-anchor camera shift recalibration** reduced simulated posture-shift RMSE from `0.08834` to `0.0251`.
  - **`TargetSelectionPipeline` (`Focus4`):** achieved `1.000` accepted accuracy on 4 valid corner fixations (`mean_completion_s = 0.9s`, `wrong_target_selection_rate = 0.0`, `accidental_request_rate = 0.0`) with `0.20` clean abstention on the simulated `NEUTRAL` low-confidence trial (`confidence = 0.40`).

---

## 4. GazeNet V4 Research & External Architecture/Dataset Survey (Milestone I)

### Upgraded Colab V4 Package (`exports/ARGUS_GazeNet_V4_Colab.zip`)
Rebuilt via `scripts/build_colab_v4_package.py`:
- **Architecture (`ARGUSGazeNetV4`):** Depthwise-separable SE-CNN eye encoder + right-eye horizontal flip + 4-token `DualEyeAttentionFusion` (`[eL, eR, |eL - eR|, geom_token]`) + `geom_prior + gaze_residual` + heteroscedastic `log_var_head`.
- **Upgrades Added in P14:**
  - Realistic photometric augmentation (`gain`, `bias`, Gaussian noise), **sensor defocus blur (`3x3` avg-pool, p=0.35)**, and **partial upper-eyelid occlusion strip (`cut_h = H // 5`, p=0.20)** for downward-gaze / squint robustness.
  - Wired actual frozen V1 teacher forward distillation (`--teacher-pt`) during Colab GPU training.
  - Preserves participant-disjoint MPIIFaceGaze test participants (`p00`, `p01`, `p10`) without leakage.

### Pretrained Architectures & Datasets Evaluated (No Auto-Downloads Performed)
1. **MobileGaze (`yakhyo/gaze-estimation`, MIT License):** Audited and already supported via `src/gaze/mobilegaze.py` (`MobileNetV2` / `MobileOne-S0`, Gaze360 `448x448` full-face crops, 90+90 binned softmax expectation -> radians). Weights downloaded explicitly only via `scripts/download_mobilegaze_weights.py`.
2. **ETH-XGaze:** Supported structurally by `ETHXGazeAdapter` (`src/gaze/datasets.py`); `.h5`/`.label` `[pitch, yaw]` normalized cleanly via `normalize_eth_xgaze_label`. Licensing requires non-commercial research academic registration; high-res extreme head-pose distribution (`±70°`) complements MPIIFaceGaze for domain adaptation when manually downloaded.
3. **GazeCapture (MIT):** Supported structurally by `GazeCaptureAdapter` (`src/gaze/datasets.py`); 2D tablet/mobile camera-plane dot coordinates normalized via `normalize_gazecapture_target`. Requires academic license agreement; ideal for camera-to-screen appearance diversity on desktop/tablet setups.

---

## 5. Honest Target Gap Tracking (P14 Objectives)

| Evaluation Objective | Target | Latest Verified Status |
| :--- | :--- | :--- |
| Overall normalized screen RMSE | `<= 0.070` | **Pending live human V5 trial** (previous live V4 `learned_calibration_layer` was `0.2532` due to fixed overfitting bug) |
| Vertical / Horizontal RMSE reduction | `-60% V` / `-40% H` | **Pending comparable paired live trials** |
| Focus4 / Horizontal2 live human task success | `>= 95%` | **Pending live human trials** (`100%` verified only on offline synthetic `TargetSelectionPipeline` & discrete fixtures) |
| Hand generalization across multiple participants | Multi-participant accuracy | **Single participant `p001` only (`91.0%` V2 `s06`)**; `p002`/`p003` collection pending |
| Unintended simulated movement (negative trials) | `0` unintended moves | **`0` in offline `s06` & unit test negative fixtures** |
| Laptop integrated FPS | `>= 20 FPS` | **`29.6 FPS` est Mobility / `172.3 FPS` est Comm (`threads=2`, offline frames)**; full GUI webcam live FPS measured on launch |
| Raspberry Pi 4B integrated FPS | `>= 15 FPS` target | **Pending actual `aarch64` Pi 4B hardware measurement** |
