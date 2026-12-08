# NRL_ARGUS — P13-C Root-Cause Analysis of Vertical Gaze & Live Calibration Failure

**Audit Scope:** Full end-to-end trace from webcam BGR frame -> MediaPipe FaceLandmarker / HandLandmarker -> eye crop & canthal feature extraction -> head-pose conjugation -> GazeNet / Geometric prediction -> screen feature selection & calibration regression -> viewport hit-testing. Measurements combine direct code inspection, deterministic `p04`/`p11` MPIIFaceGaze validation-subset replay (`n=229` matched frames; test split untouched), and deterministic PyTorch-vs-ONNX full-pipeline replay.

---

## 1. Verified Root Causes (Empirically & Code-Proven)

### RC-1: 2D-Only Feature Bottleneck & Joint Polynomial Overfitting for Neural Backends
- **Verified Location:** `src/gaze/inference.py` (`extract_screen_feature_vector`, prior P12.1 behavior) & `src/gaze/screen_calibration.py` (`compare_screen_calibrators`).
- **Mechanism:**
  1. For `geometric`, `extract_screen_feature_vector` supplied **7D** features (`yaw, pitch, iris_rel_x, iris_rel_y, head_yaw, head_pitch, head_roll`), letting screen calibration directly regress vertical screen Y from raw `iris_rel_y` and head pitch.
  2. For ALL neural backends (`gazenet_ds_cnn_full`, `gazenet_ds_cnn_onnx`, `gazenet_mobilenetv3_full`, `hybrid_gaze_v2`), `extract_screen_feature_vector` **discarded all 5 iris/head features** and emitted only **2D** `[nn_yaw_rad, nn_pitch_rad]`.
  3. On desktop 9-point calibration where the user keeps head steady, eyeball vertical pitch spans only ~`±4°–7°`, whereas MPIIFaceGaze full-dataset Pitch MAE is `3.5948°` (DS-CNN) / `5.0752°` (MobileNetV3). Fitting un-CV'd joint 2nd-degree polynomials (`[1, y, p, y^2, y*p, p^2]`, `alpha=0.05`) over burst samples produced `0.2085`–`0.2923` live screen RMSE vs `0.1445` for geometric.
- **Resolution Applied (P13-D):** Neural calibration in `run_eye_diagnostic.py` & `run_argus.py` now uses combined **7D** (`include_geom_with_neural=True`) + grouped-target CV **`IndependentXYRidgeCalibrator`** fitting horizontal X and vertical Y independently with separate `alpha_x` / `alpha_y` and degree selection.

### RC-2: Calibration Collection Burst-Sampling Without Fixation Quality or Spacing Filtering
- **Verified Location:** `scripts/run_eye_diagnostic.py` (`L467-481`), `scripts/run_argus.py` (`L649-663`).
- **Mechanism:** Calibration previously captured 8 consecutive frames immediately after `cal_settle_until` (`~0.25–0.4s` burst) with zero blink rejection, zero occlusion/head-pose check, zero inter-frame duplicate suppression, and zero temporal spacing. Any mid-saccade arrival or blink corrupted all samples for that dot, AND failed `DIAGNOSTIC_ONLY` runs overwrote `screen_calibration_<backend>.json`.
- **Resolution Applied (P13-D):** Wired `check_sample_quality()` (blinks, occlusion, EAR, head tilt, duplicate suppression), `>= 0.06s` sample spacing, `validate_calibration_diversity()`, and non-destructive storage on failed attempts.

### RC-3: Uncalibrated Geometric Pitch Compensation Degrades Vertical Correlation on Genuine Data
- **Verified Replay Evidence (`p04`/`p11`, `n=229` matched frames):**
  - Raw `iris_rel_x` vs ground-truth yaw: `r = -0.7334`
  - Raw `iris_rel_y` vs ground-truth pitch: `r = -0.4348`
  - `geometric_features_to_continuous_yaw_pitch` (`comp_y = iris_rel_y + 0.15 * sin(head_pitch_rad)`): **`pitch MAE = 17.14° (r = 0.390)`** vs raw `-iris_rel_y` (`r = 0.435`) and `comp_y` with `-0.15 * sin(head_pitch_rad)` (`r = 0.398`). Meanwhile `DS-CNN` achieved `pitch MAE = 3.18° (r = 0.836)` on the exact same frames!
  - Furthermore, MediaPipe `facial_transformation_matrixes` `head_yaw` / `head_pitch` diverged from MPIIFaceGaze PnP `head_rvec` (`abs_mean = 0.264 rad` yaw / `0.187 rad` pitch, `corr = +0.25 / +0.31`, with pitch sign/offset offset on stationary crops vs `corr = +0.926` roll), while `eye_crop` pixel L1 difference between MediaPipe corners (`33,133,362,263`) and MPIIFaceGaze 4-corner labels was `[16.49, 12.64]` (`0..255`).

### RC-4: Session-to-Session Calibration Variance vs Model Equivalence (PyTorch vs ONNX)
- **Verified Replay Evidence:** Running identical genuine `p04`/`p11` frames (`n=229`) and identical deterministic calibration sequences through PyTorch and ONNX backends (`scripts/replay_gaze_pipeline_p13.py`) yielded:
  - `ds_cnn_full` PyTorch vs ONNX max raw diff: `3.58e-07` rad (`< 1e-6`), identical calibrated XY.
  - `mobilenetv3_full` PyTorch vs ONNX max raw diff: `1.95e-06` rad, identical calibrated XY.
- **Conclusion:** Live difference between `0.2536` (DS-CNN PT) and `0.2085` (DS-CNN ONNX) was **session-to-session human fixation/head-pose variance during separate calibration attempts**, NOT numerical divergence between PyTorch and ONNX models.

### RC-5: Stale Geometric Schema & Non-Hashed Backend Calibration Isolation
- **Verified Location:** `models/gaze/gaze_calibration.json` (`v2_head_compensated` stale schema), `src/gaze/screen_calibration.py` (`screen_calibration_path_for_backend` keyed by backend name string only, not checkpoint SHA-256).
- **Resolution Applied (P13-D):** Integrated `CalibrationRegistry` keyed by `(user_id, gaze_backend, camera_signature, checkpoint_sha256, screen_geometry, preprocessing_version)` in `run_eye_diagnostic.py` & `run_argus.py`.

---

## 2. MediaPipe Warning Trace (`NORM_RECT without IMAGE_DIMENSIONS`)
- **Measured Isolation Test:**
  - `MediaPipeFaceLandmarker` on `640x480` image: **0 `NORM_RECT` warnings**.
  - `MediaPipeHandLandmarker` on both `640x480` AND square `640x640` `mp.Image`: emits `W0000 ... landmark_projection_calculator.cc:81] Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI`.
- **Verdict:** Emitted internally by the packaged MediaPipe `hand_landmarker.task` Tasks subgraph (unrelated to eye landmarks or vertical gaze failure).

---

## 3. Hypotheses Pending Further Live Human Testing (Not Yet Conclusive)
1. **Palpebral/Iris Compression at `64x96` Crop Resolution:** Desktop webcam vertical iris travel is ~`3–5 px` inside `64x96` eye patches; whether personalized direct 2D feature regression (`P13-E`) + discrete classification (`P13-F`) outperforms neural angle regression on real human desktop trials remains to be measured live.
2. **Upper-Eyelid Ptosis / Partial Squint During Look-Down:** Upper eyelid descent during downward gaze can bias MediaPipe upper iris/eyelid geometry asymmetrically across subjects (`Top` vs `Bottom` per-region RMSE).
