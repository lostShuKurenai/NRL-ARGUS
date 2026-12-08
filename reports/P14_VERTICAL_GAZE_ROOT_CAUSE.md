# NRL_ARGUS P14 — Vertical Gaze Pipeline Root-Cause Audit (Milestone B)

**Scope:** Complete end-to-end trace across `camera -> landmarks -> eye crops -> geometry -> neural inference -> calibration -> filtering -> viewport -> dwell`, incorporating the latest 16-point standalone Eye Lab run (`gazenet_ds_cnn_onnx`, `learned_calibration_layer`, overall RMSE `0.2532`, H RMSE `0.1209`, V RMSE `0.2224`, `DIAGNOSTIC_ONLY`, startup log `schema=v1_raw, stale=True`).

---

## 1. End-to-End Pipeline Trace Verification

| Stage | Module / Function | Verified Coordinate & Sign Convention | Status |
| :--- | :--- | :--- | :--- |
| 1. Camera Frame | `OpenCVCamera.read` (`src/camera/opencv_camera.py`) | Unmirrored BGR `(H, W, 3)`, `+X` right, `+Y` down | Consistent |
| 2. Face & Iris Landmarks | `MediaPipeFaceLandmarker` (`src/eye/mediapipe_face_landmarker.py`) | Normalized `[0,1]` unmirrored optical space, 478 landmarks w/ iris `469..472`, `474..477` | Consistent |
| 3. Eye Geometry & Roll Frame | `extract_eye_geometry`, `_iris_relative_position` (`src/eye/features.py`) | Rigid canthal `+u` (right), `+v` (down), `rel_y = 0.5 + dot(v) / (0.40 * canthal_span)` | Consistent; vertical travel compressed |
| 4. Neural Crops & `face_geom` | `extract_live_eye_crops_and_geom`, `_prepare_gazenet_inputs` (`src/gaze/datasets.py`, `src/gaze/inference.py`) | `(96x64)` crops around corners `(33,133)` & `(362,263)`, ImageNet norm, GL->OpenCV pose conjugation `C=diag(1,-1,-1)` | Domain & pose mismatch vs MPIIFaceGaze (see V-RC-3) |
| 5. Inference Engine | `GazeInferenceEngine` (`src/gaze/inference.py`) | Continuous `[yaw_rad, pitch_rad]` (`+pitch` = up), PT/ONNX parity verified (`< 1e-5` rad) | Equivalent PT/ONNX |
| 6. Calibration & Selector | `compare_screen_calibrators`, `CalibrationRegistry` (`src/gaze/screen_calibration.py`) | `(N, 7)` or `(N, 2)` -> normalized screen `[0,1]^2`; `IndependentXYRidge` vs `LearnedScreenCalibrator` | Overfitting & ranking flaw (see V-RC-1) |
| 7. Temporal Filtering & Dwell | `GazeCursorSmoother`, `FixationDetector`, `PatientCommunicationController` | Adaptive EMA (`deadzone=0.006`), `DisplayViewportTransform`, hysteresis (`0.025`), dwell | Consistent |

---

## 2. Verified Bugs & Structural Causes (Code & Artifact Proven)

### V-RC-1: `LearnedScreenCalibrationLayer` Overfitting & Model-Selection Bias on 16-Point Live Data
- **Observed Symptom:** Latest 16-point run with `gazenet_ds_cnn_onnx` selected `learned_calibration_layer` with overall RMSE `0.2532` (H RMSE `0.1209`, V RMSE `0.2224`), `selection_validation: failed`, `MODE=DIAGNOSTIC_ONLY`.
- **Verified Mechanism (`src/gaze/screen_calibration.py`):**
  1. `expand_gaze_poly_features()` expands 7D input `[nn_yaw, nn_pitch, iris_x, iris_y, head_yaw, head_pitch, head_roll]` to **15 features** (`[1, f, f^2]`).
  2. `LearnedScreenCalibrationLayer(in_features=15, hidden_dim=24)` contains **466 trainable weights** fitted via 250 steps of AdamW (`weight_decay=1e-3`) on correlated repeated samples from just **16 distinct screen coordinates** (effective independent DoF <= 16).
  3. `compare_screen_calibrators()` previously ranked candidates solely on raw validation RMSE (`round(rmse, 2)`) without internal grouped-target CV variance penalties or preferring simpler Ridge/IndependentXY models when complex residual layers generalize poorly on out-of-grid targets. Non-linear polynomial/residual terms memorize spurious head-pose jitter during FIT and extrapolate poorly on vertical `VAL` targets.
- **Note on Non-Destructive Safety:** `models/gaze/screen_calibration_gazenet_ds_cnn_onnx.json` remained intact at `0.2085` (`DIAGNOSTIC_ONLY`) because failed `DIAGNOSTIC_ONLY` sessions do not overwrite valid calibrated profiles.

### V-RC-2: Why Eye Lab Reported `schema=v1_raw, stale=True` After Stale Legacy Profile Refusal
- **Verified Mechanism (`scripts/run_eye_diagnostic.py:352` & `src/gaze/inference.py:215-235`):**
  1. `GazeInferenceEngine.__init__` initializes `self._calibration = GazeCalibrationProfile()` whose default dataclass field `calibration_schema_version` is `"v1_raw"`.
  2. When `GazeInferenceEngine.initialize()` refuses `models/gaze/gaze_calibration.json` (`schema="v2_head_compensated" != "v3_canthal_corner_head_compensated"`), `self._calibration` remains the uncalibrated default `"v1_raw"` instance.
  3. Eye Lab (`run_eye_diagnostic.py:352` prior to P14 Milestone A fix) printed `gaze_eng.calibration_profile.calibration_schema_version` instead of querying the `CalibrationRegistry` / `screen_calibration` profile schema (`v3_canthal_corner_head_compensated` / uncalibrated). Fixed cleanly in P14 Milestone A so Eye Lab now prints the true screen calibration schema (`screen_schema=...`) and backend isolation status.

### V-RC-3: Low Vertical Optical Signal-to-Noise Ratio & Head-Pose / Landmark Domain Shift
- **No Sign Inversion Found:** Coordinate sign checks confirm `iris_rel_y` (`+` down in `features.py:108`), neural `pitch_rad` (`+` up in `vector_to_yaw_pitch_np`), and fallback screen `y = 0.5 - pitch / 0.14` (`run_argus.py:864`, `run_eye_diagnostic.py:642`) share consistent signs; no vertical sign inversion exists.
- **Verified Vertical Dynamic Range Compression:** Across a ~19 cm laptop screen height at ~55 cm viewing distance, vertical ocular travel spans roughly `±4.5°` (only ~`3.5–5.5 px` inside a `640x480` frame where `eye_span ≈ 26–38 px`), versus `~±15–17°` (`~11–14 px`) horizontally (~2.5x higher optical SNR).
- **Verified Landmark & Head-Pose Domain Mismatch vs MPIIFaceGaze (`n=229` p04/p11 replay):**
  1. MediaPipe `facial_transformation_matrixes` pitch diverges from MPIIFaceGaze PnP `head_rvec` (`mean abs diff = 0.187 rad ≈ 10.7°`, `r = +0.31`), shifting neural `face_geom[1]` (`head_pitch`).
  2. `_crop_eye_patch_rgb` (`1.8 * eye_span` -> `96x64`) around MediaPipe eye corners `(33,133,362,263)` differs from MPIIFaceGaze 4-corner labels (`L1 = [16.49, 12.64]` / 255).
  3. In the geometric fallback (`src/gaze/inference.py:112`), `comp_y = iris_rel_y + 0.15 * sin(head_pitch_rad)` degraded vertical correlation (`17.14°` pitch MAE, `r=0.390` vs raw `-iris_rel_y` `r=0.435`).
- **Verification of PyTorch vs ONNX Parity:** Prior replay confirmed PyTorch and ONNX produce identical predictions (`< 3.6e-7` rad max diff for DS-CNN), proving ONNX export is NOT causing vertical error.

### V-RC-4: Camera Compression, Lighting, and Adjacent-Frame Autocorrelation
- Typical integrated laptop webcams run `640x480` MJPG with auto-exposure compression and occasional backlighting, lowering iris-sclera edge gradient inside `31–45 px` high raw eye crops.
- When 8 fit samples are collected over ~0.5 s at `>=0.06s` spacing, subtle blinking/head drift can bias all samples of a dot similarly unless outlier-trimmed by target group and validated on spatially separated targets/sessions.

---

## 3. Hypotheses Requiring Controlled Live Human Comparison (Not Yet Proven)
1. **`1280x720` Capture vs `640x480` Capture:** Higher sensor resolution should increase vertical iris excursion from ~4 px to ~7–9 px if the webcam maintains `>= 25 FPS` without motion blur under indoor lighting. (Requires live hardware A/B measurement.)
2. **Upper-Eyelid Ptosis / Squint Nonlinearity on Lower Targets (`y > 0.70`):** Looking down drops the upper eyelid across the upper iris rim, altering MediaPipe upper iris landmarks `(475, 470)` and dark upper-crop brightness asymmetrically compared with upward gaze.
3. **Personalized Head-Pose Residual Gain per User:** A subject-specific linear pitch term `(head_pitch_rad - head_pitch_0)` fitted strictly on independent target means may cancel individual camera elevation offset better than fixed `+0.15 * sin(head_pitch)`.
