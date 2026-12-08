# NRL_ARGUS P14 — ARGUS Assist UI V2 & Eye Lab Accessible UI Guide

## 1. Shared Accessible Components (`src/iot/patient_ui.py` & `src/iot/ui_assets.py`)

Both the unified assistive app (`scripts/run_argus.py`) and the standalone Eye Tracking Lab (`scripts/run_eye_diagnostic.py`) share the exact same `PatientCommunicationController`, `DisplayViewportTransform`, and cached local pictorial assets (`assets/pictograms/`).

- **Local Offline Pictograms (`assets/pictograms/`):**
  - `water.png`: Clear drinking water glass (`Water` / `पानी`)
  - `meal.png`: Indian vegetarian thali (`Meal` / `भोजन`)
  - `washroom.png`: Recognizable toilet pictogram (`Washroom` / `शौचालय`)
  - `help.png`: Assistance call-bell & medical cross (`Help` / `मदद`)
  - Plus `medicine.png`, `pain.png`, `repositioning.png`, `emergency.png`, `confirm.png`, `cancel.png` (all original CC0/MIT local assets listed in `assets/pictograms/LICENSE.md`).
- **Zero Per-Frame Disk/Resize Overhead:** `load_cached_pictogram_bgra()` and `render_cached_hindi_strip()` use bounded `lru_cache` keyed by `(asset_key, size_px)` and `(text, font_px, color_bgr)`.
- **Webcam Picture-in-Picture (PiP):** Disabled by default (`--pip` enables at startup; press **`[I]`** to toggle live).

---

## 2. Layouts & Visual Indicators

1. **Fullscreen Focus4 (`--layout focus4`):**
   - Four equal high-contrast pictorial tiles occupying ~90%+ of usable canvas area.
   - Modal confirmation splits cleanly into **50% CONFIRM / 50% Cancel** before dispatching any caregiver alert to `ARGUS Care`.
2. **Horizontal-2 (`--layout horizontal2`):**
   - Two full-height side-by-side targets requiring zero vertical eye sweep across 4 rotating pages (`Water`/`Meal`, `Washroom`/`Help`, `Medicine request`/`Pain`, `Repositioning`/`Emergency help`).
3. **Diagnostic (`--layout diagnostic`):**
   - Preserves real-time eye landmarks, yaw/pitch telemetry, raw vs smoothed cursor pad, jitter, fixation duration, and live Camera Quality Assistant guidance.

### Visual Cursor & Feedback Legend
- **Orange Hollow Diamond:** Raw unsmoothed calibrated gaze estimate.
- **Green/Cyan Ring + Progress Arc:** Filtered gaze cursor + circular dwell progress (plus horizontal progress bar along hovered tile bottom edge).
- **`CANDIDATE` Outline:** Assisted proximity highlight without forcing uncalibrated or uncertain selections.
- **Themes (`--theme dark | light | high_contrast`):** Cycle live with **`[T]`**.

---

## 3. Verified Launch Commands

```bash
# Unified Application (Fullscreen Focus4 + DS-CNN ONNX + ARGUS Care LAN)
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --calib-points 16

# Standalone Eye Lab (Fullscreen Focus4 default, switchable to Horizontal2 / Diagnostic via [L])
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --calib-points 16

# Standalone Eye Lab (Horizontal-only 2-tile mode)
.venv/bin/python scripts/run_eye_diagnostic.py --gaze-backend gazenet_ds_cnn_onnx --layout horizontal2 --horizontal-calib --fullscreen
```

### Runtime Keyboard Controls
- **`[L]`**: Cycle layouts (`focus4 -> horizontal2 -> diagnostic`)
- **`[T]`**: Cycle UI themes (`dark -> light -> high_contrast`)
- **`[I]`**: Toggle optional small webcam Picture-in-Picture (PiP, off by default)
- **`[` / `]`**: Decrease / increase dwell duration (`0.5s` – `4.0s`)
- **`[N]` / `[P]`**: Next page / toggle auto-scan in `horizontal2`
- **`[C]`**: Start personalized calibration (`FIT` + independent `VAL` targets)
- **`[B]`**: Cycle gaze backend (in Eye Lab)
- **`[M]`**: Toggle diagnostic mouse pointer (testing without gaze)
- **`[1-4]` / `[Enter]` / `[Esc]`**: Direct selection / confirm / cancel
