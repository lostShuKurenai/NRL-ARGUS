# Pretrained MobileGaze (`yakhyo/gaze-estimation`) Audit & Integration

## 1. Source, License & Checkpoint Provenance
- **Upstream Repository:** `https://github.com/yakhyo/gaze-estimation`
- **License:** **MIT License** (permissive; compatible with NRL_ARGUS non-commercial assistive research & local redistribution).
- **Pretrained Training Corpus:** Gaze360 (`200` epochs).
- **Official Release Assets (`weights` tag):**
  - `mobilenetv2.pt` (~9.59 MB PyTorch weights) / `mobilenetv2_gaze.onnx` (~9.34 MB ONNX)
  - `mobileone_s0.pt` / `mobileone_s0_fused.pt` / `mobileone_s0_gaze.onnx`

## 2. Input, Normalization & Gaze Angle Conventions

| Property | Pretrained MobileGaze (`yakhyo/gaze-estimation`) | Experimental `ARGUSGazeNet` (`ds_cnn`) | Geometric Baseline (`GeometricGazeEstimator`) |
|---|---|---|---|
| **Input Region** | Full face crop (`448 x 448` RGB, 25% margin) | Dual eye crops (`2 x 64 x 96` RGB) + `8D` face geom | MediaPipe bilateral eye/iris ratios + 3D head pose |
| **Normalization** | ImageNet RGB (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`) | `[0, 1]` scaled RGB eye patches + normalized corners/pose | Rigid corner canthal baseline (`v3_canthal_corner_head_compensated`) |
| **Output Representation** | `90` yaw + `90` pitch classification bins (`bin_width=4 deg`, `offset=180 deg`) decoded via softmax expectation -> `radians` | Direct continuous `[yaw_rad, pitch_rad]` regression via smooth-L1 + geodesic loss | Direct continuous `[yaw_rad, pitch_rad]` + 5-target thresholds |
| **Zero-Dependency Local Status** | Pure PyTorch inference adapter (`src/gaze/mobilegaze.py`); weights downloaded on demand via `scripts/download_mobilegaze_weights.py` (ONNX optional if `onnxruntime` installed) | Runs directly with local `torch 2.15.0+cpu`; weights in `models/gaze_net_exp/` | Built-in, zero extra weight files, runs cleanly on desktop & Pi 4B |

## 3. Safe Loading & Promotion Policy
1. PyTorch checkpoints load with `torch.load(..., map_location="cpu", weights_only=True)` and verify explicit presence of `fc_yaw` / `fc_pitch` heads plus tensor shape compatibility before activation.
2. Switching backends (`geometric` / `gazenet_ds_cnn` / `mobilegaze_mobilenetv2` / `mobilegaze_mobileone_s0` / `mobilegaze_onnx`) **invalidates incompatible screen calibrations** unless a matching per-backend `models/gaze/screen_calibration_<backend>.json` exists.
3. Neither `ARGUSGazeNet` nor `MobileGaze` is auto-promoted as the active default communication backend until validated independently on live human desktop tests and/or full participant-disjoint evaluation.
