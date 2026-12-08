# NRL_ARGUS P14 — Live Gaze Testing, Camera Quality & Calibration V5 Guide

## 1. Before You Calibrate (Camera Quality Checklist)

In `diagnostic` layout (`[L]` in Eye Lab), the **Camera Quality Assistant** reports live metrics and guidance:
- **`Improve front lighting.`**: Keep indoor illumination evenly on your face (avoid bright windows behind you; real diagnostic captures showed eye ROI luminance `35–37 / 255` with backlighting).
- **`Move closer.` / `Move slightly farther back.`**: Aim for `RELATIVE_DISTANCE: OPTIMAL` (`inter-ocular ratio ~0.09–0.28`, `eye_span >= 20 px`).
- **`Keep your face centered.`**: Align both eyes cleanly near the center of the webcam frame without heavy head roll/pitch.
- **`Camera position changed. Recalibration required.`**: If you shift seating position or laptop lid angle, run a fresh `[C]` calibration.

---

## 2. Step-by-Step Live Gaze Evaluation Workflow

### Step A: Start Standalone Eye Tracking Lab (`gazenet_ds_cnn_onnx`)
```bash
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --calib-points 16 --fullscreen
```
1. Switch briefly to **`[L]` (`diagnostic`)** to verify green camera lighting feedback (`Camera & lighting quality GOOD`) and steady eyes open (`EAR > 0.22`).
2. Press **`[L]`** back to **`focus4`** (or keep `diagnostic` if observing cursor pad).
3. Press **`[C]`** to start **16-point personalized calibration + 4 independent off-grid validation targets**:
   - Look squarely at each red dot; keep your head steady.
   - Sample spacing (`>= 0.06s`), blink/occlusion rejection, and per-target outlier trimming protect calibration quality automatically.
4. Observe the console summary printed when calibration finishes:
   - `CONTINUOUS_CURSOR`: Full cursor & Focus4 gaze selection unlocked (`overall RMSE <= 0.070`).
   - `DISCRETE_4_QUADRANT`: Quad accuracy `>= 90%` unlocked for Focus4 pictorial tiles.
   - `HORIZONTAL_ONLY`: Horizontal left/right validated (`>= 90%`, H RMSE `<= 0.12`) -> switch to **`horizontal2`** via **`[L]`** for zero-vertical-sweep communication!
   - `DIAGNOSTIC_ONLY`: Calibration quality insufficient for autonomous dwell selection (re-test lighting or recalibrate; failed runs do NOT overwrite previously valid profiles).

### Step B: Test `horizontal2` Communication Without Vertical Eye Strain
```bash
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --fullscreen
```

### Step C: Guided Personalized Gaze Data Collection (Optional Offline Comparison)
```bash
.venv/bin/python scripts/collect_personalized_gaze.py --user p001 --session live_16pt --calib-points 16 --gaze-backend gazenet_ds_cnn_onnx
```

---

## 3. Troubleshooting Honest Findings
- **Vertical RMSE > Horizontal RMSE:** Across typical laptop webcams (`640x480` at ~55 cm), vertical eye excursion is ~2.5x smaller in pixels (`~3.5–5.5 px`) than horizontal excursion (`~11–14 px`). Calibration V5 now prevents over-parameterized MLP layers from overfitting noisy 16-point sessions (`LinearRidge` / `IndependentXYRidge` preferred when validation margin `< 0.015`).
- **Stale Schema Safety:** Legacy `v2_head_compensated` files are never silently activated; Calibration V5 writes `v3_canthal_corner_head_compensated` into `CalibrationRegistry` keyed cleanly by `(user_id, gaze_backend, camera_signature, checkpoint_sha256, screen_geometry)`.
