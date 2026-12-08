# NRL_ARGUS — ARGUS-GazeNet Dataset Research, Architecture & Deployment Report

- **Target Application:** Webcam-based screen cursor control and assistive caregiver communication (**NOT** wheelchair mobility; physical motor outputs remain disabled).
- **Note on Dataset Downloads:** Per project rules, no external datasets were downloaded automatically and no registration/licensing gates were bypassed.

---

## 1. Official Gaze Dataset Comparison & Licensing

| Dataset | Official Source / Access | License & Permitted Usage | Storage Size & Scale | Annotation Format | Coordinate System & Camera Params | Participant Diversity | Pretrained Checkpoints |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GazeCapture** (CVPR 2016) | [CSAILVision/GazeCapture](https://github.com/CSAILVision/GazeCapture) / `gazecapture.csail.mit.edu` (institutional email registration required) | Custom MIT Research License (**academic/research only**; redistribution prohibited) | Tens of GB uncompressed; ~2,445,504 frames | Raw `.jpg`/`.png` frames + per-frame JSON (`dotInfo.json`, `appleFace.json`, `appleLeftEye.json`, `appleRightEye.json`) | Screen plane `(x_cam, y_cam)` in cm relative to mobile front camera; orientation metadata; no full DSLR intrinsics | **1,474 subjects** (crowdsourced mobile/tablet, high diversity) | `iTracker` reference weights (research-only terms) |
| **ETH-XGaze** (ECCV 2020) | [ait.ethz.ch/projects/2020/ETH-XGaze](https://ait.ethz.ch/projects/2020/ETH-XGaze) / [xucong-zhang/ETH-XGaze](https://github.com/xucong-zhang/ETH-XGaze) | **CC BY-NC-SA 4.0** (non-commercial research only) | ~130 GB (`224x224` face patches), ~497 GB (`448x448`), ~7 TB raw; >1M frames | Cropped images + `.label` text or subject `.h5` (`face_patch`, `face_gaze`, `face_head_pose`, `face_mat_norm`) | Normalized virtual camera space (`-Z` facing subject), `[pitch, yaw]` radians + 3x3 `normmat` & 18 DSLR calibrations | **110 diverse participants** under 18 camera views & variable lighting | Official ResNet-50 baseline weights in repo (CC BY-NC-SA 4.0) & `ptgaze` |
| **MPIIGaze / MPIIFaceGaze** (CVPR 2015 / IEEE TPAMI 2019) | Max Planck Institute for Informatics / DaRUS repository | **CC BY-NC-SA 4.0** (**non-commercial scientific purposes only**) | **MPIIGaze:** ~2.1–2.2 GB (`.zip`, >213k raw images); **MPIIFaceGaze:** ~940 MB (37,667 face-cropped images) | `pXX/pXX.txt` (28+ cols: path, 2D screen px, 6 landmarks, 6D head pose, 3D face center `fc`, 3D gaze target `gt`) + normalized `.mat` | 3D Camera coords (`gt - fc`) + Screen coords (px) + `Calibration/Camera.mat` (`cameraMatrix`, `distCoeffs`) & `monitorPose.mat` | **15 participants** (`p00`–`p14`) across months of natural laptop webcam use | `ptgaze` & `L2CS-Net` MPIIFaceGaze weights (code MIT, weights research-only) |
| **Gaze360** (ICCV 2019) | `gaze360.csail.mit.edu` / `erkil1452/gaze360` | Custom **Non-Commercial Research Use Only** license | ~28.45 GB (`.tar`/torrent archives) | `metadata.mat` + `imgs/` (`person_head_bbox`, `target_pos3d`, `person_identity`, spherical gaze) | Ladybug Camera (`+Z` up) & Eye Coord (`+Y` up, `+X` left, `-Z` away `[0,0,-1]` = at camera); full 360° yaw/pitch | **238 subjects** indoor & outdoor multi-view | Official Gaze360 Pinball-LSTM & `L2CS-Net` ResNet50 (`L2CSNet_gaze360.pkl`, research-only) |

### Recommended Acquisition Order for NRL_ARGUS
1. **Pilot Pre-training / Fine-tuning (Best Size-to-Webcam Match):** **MPIIFaceGaze (~940 MB)** — real laptop webcam domain, small download, full intrinsic `Camera.mat` + `monitorPose.mat`, 15 subjects for leave-subjects-out evaluation.
2. **Scale-up / Head-Pose Diversity:** **ETH-XGaze 224×224 (~130 GB, or subset of subject shards in Colab/Drive)** — 110 subjects with wide head pose & lighting variation for pretraining before MPIIFaceGaze / user calibration fine-tuning.
3. **Cross-Dataset Evaluation:** Subset of **Gaze360** filtered to frontal webcam hemisphere (`|yaw| <= 65°` via `Gaze360Adapter.is_frontal_webcam_compatible`) or **GazeCapture** after institutional registration approval.

---

## 2. Recommended Pretrained Checkpoint Strategy

- **Architecture & Transfer Learning Rule:** Code frameworks (`ptgaze`, `L2CS-Net`, `torchvision`) carry permissive **MIT / BSD** licenses for source code, whereas weights trained on ETH-XGaze / MPIIFaceGaze / Gaze360 inherit **non-commercial research restrictions**.
- **Recommended Checkpoints:**
  1. **Commercial-clean transfer learning backbone:** `torchvision.models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)` (ImageNet-1K pretrained) adapted into `ARGUSGazeNetConfig(backbone="mobilenet_v3_small", pretrained_backbone=True)` (~`1.0M` params) for Colab GPU fine-tuning.
  2. **Ultra-lightweight edge / zero-extra-dep architecture (`ARGUS-GazeNet ds_cnn`):** Shared Depthwise-Separable + Squeeze-and-Excitation dual-eye encoder (`(3, 64, 96)` left & mirrored right eye) + 8D facial geometry MLP -> `97,146` total parameters (`~0.37 MB` FP32), measured at **`5.79–6.83 ms`** CPU batch=1 latency locally.
  3. **Non-commercial academic reference teacher/baseline:** `ptgaze` ETH-XGaze / MPIIFaceGaze ResNet or `L2CS-Net` Gaze360 weights (for offline accuracy comparison under non-commercial research terms).

---

## 3. Four-Model Comparison Matrix

| Model Family | Implementation in Repo | Input Representation | Output & Calibration | Role Separation |
| :--- | :--- | :--- | :--- | :--- |
| **1. MediaPipe Geometric Baseline** | `GeometricGazeEstimator` (`src/gaze/estimator.py`) | Bilateral iris ratio `(iris_rel_x, iris_rel_y)` + head yaw/pitch compensation | Discrete `LEFT/RIGHT/UP/DOWN/CENTER` via 5-point thresholds | Existing baseline preserved |
| **2. Landmarks + Lightweight Regressor** | `LandmarkGazeMLP` (`src/gaze/gaze_net.py`) & `RidgeScreenCalibrator` (`src/gaze/screen_calibration.py`) | 8D MediaPipe iris/head geometry | Continuous `[yaw, pitch]` or `(screen_x, screen_y)` via Ridge / Residual MLP | Fast zero-crop baseline |
| **3. Pretrained Appearance-Based Model** | `ARGUSGazeNetConfig(backbone="mobilenet_v3_small", pretrained_backbone=True)` / `ptgaze` | Dual-eye crops + geometry (or full-face patch) | Continuous `[yaw, pitch]` rad -> 9/16-pt calibration | Colab GPU transfer learning |
| **4. ARGUS-GazeNet (Dual-Eye + Geom CNN)** | `ARGUSGazeNet` (`src/gaze/gaze_net.py`) | Left eye `(3,64,96)` + mirrored right eye `(3,64,96)` + 8D facial geometry | Continuous `[yaw, pitch]` rad -> 9/16-pt screen calibration + large-target fallback | Cursor & caregiver UI only |

---

## 4. Smoke-Test Results (`scripts/train_gazenet.py --smoke-test`)

- **Scope:** `synthetic_fixture_pipeline_smoke_test_only` (deterministic fixture images, **not** real gaze accuracy).
- **Verified:** Participant-independent splits (`train: 4`, `val: 1`, `test: 1`), preprocessed tensor shapes `(3, 64, 96)` + `(8,)`, 2-epoch PyTorch training + `nrl_argus_gazenet_ckpt_v1` save/reload (`97,146` parameters), **`5.79 ms`** CPU batch=1 latency, and ONNX export readiness (`reports/gazenet_smoke_test.json`).

---

## 5. Estimated GPU Training, Storage & Raspberry Pi Feasibility

- **Colab GPU Training (NVIDIA T4 16 GB VRAM, AMP FP16):**
  - Pilot `20,000–50,000` preprocessed eye-crop samples (`64x96` RGB uint8 NPZ): **`~1.1–2.8 GB`** disk/RAM.
  - `ARGUS-GazeNet (ds_cnn, 97k params)` 30 epochs @ batch 128 on T4: **~8–15 minutes** estimated.
  - `ARGUS-GazeNet (mobilenet_v3_small, ~1.0M params)` 30 epochs @ batch 128 on T4: **~15–30 minutes** estimated.
- **Raspberry Pi 4 / 5 ARM64 Deployment Plan:**
  - Export best checkpoint to ONNX (`opset=17`, dynamic batch axis) in Colab after training (`pip install onnx onnxruntime`).
  - Run `onnxruntime` ARM64 benchmark on Pi 4/5 (comparing `ds_cnn` vs `mobilenet_v3_small` INT8/FP32 latency alongside MediaPipe/LiteRT FaceLandmarker at `20–30 FPS`).
  - Do **not** assume desktop x86_64 `torch`/`mediapipe` wheels work unchanged on ARM64; benchmark on target ARM64 OS before integration.
