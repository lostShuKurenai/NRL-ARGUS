# ARGUS Assist — Patient Communication Platform User Guide (V3)

## Overview
**ARGUS Assist V3** (`src/iot/patient_ui.py`, `src/iot/ui_assets.py`, `src/reach/speech.py`) enables wheelchair users to communicate essential needs locally (offline-first) using gaze dwell selection, keyboard shortcuts, or clearly labelled diagnostic mouse control, and delivers alerts and replies with **ARGUS Care V3**.

## Launching ARGUS Assist
```bash
# Desktop unified Assist + Care + Drive
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout focus4 --fullscreen --lan --calib-points 16

# Desktop launcher profile
.venv/bin/python scripts/argus_launcher.py assist --profile desktop

# Accessible 9-request paginated layout
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --layout paginated9 --tts

# Raspberry Pi 4B profile (bounded 2 CPU threads, communication-only isolation)
.venv/bin/python scripts/argus_launcher.py assist --profile pi
```

## Canonical 9 Patient Requests & Layouts
1. **All 9 Canonical Requests**: `Help`, `Pain`, `Water`, `Food`, `Toilet`, `Medicine`, `Yes`, `No`, `Family` (with backward-compatible legacy aliases `Meal`, `Washroom`, `Medicine request`, `Assistance`, `Repositioning`, `Emergency help`).
2. **Layouts**:
   - `focus4` (Default): 4 large quadrant tiles with modal `CONFIRM` / `Cancel`.
   - `horizontal2`: 2-tile left/right pages with auto-scan (`[N]` next, `[P]` pause/resume scan).
   - `paginated9`: 3 accessible pages showing all 9 requests with dwell-accessible `Next Page` and `Rest Eyes` tiles.
   - `grid9` (Experimental, Gated): 3×3 grid blocked for gaze unless multi-point (`>=9pt`) continuous calibration passes (4-quadrant calibration never unlocks `grid9`).
   - `diagnostic` / `legacy`: 8-tile Quick Grid, Extended Grid (`Pain` + Custom Phrases + Favorites), and Gaze Virtual Keyboard (`A–Z`, next-word predictor, `SPEAK`, `SEND`).

## Accessibility, Rest Eyes & Bilingual Voice Controls
- **Dwell Presets (`[D]`)**: `1.0s`, `1.5s`, `2.5s` (fine `[` / `]` adjustment `0.5s`–`4.0s`).
- **Look-Away Cancellation & Blink Pause**: Looking outside tile/screen bounds immediately resets dwell; `BLINK_HOLD` pauses progression without wiping progress; `TRACKING_LOST` cancels dwell cleanly.
- **Rest Eyes Mode (`[Z]` or `Rest Eyes` tile)**: Pauses gaze selection and clears pending dwell so the patient can rest or look around freely. Gaze cannot exit Rest Eyes; resume only via `[Z]`, `Space`, or Caregiver Dashboard `Caregiver Resume Rest Eyes`.
- **Bilingual EN / HI Voice (`--tts`, `SpeechQueueService`)**: Non-blocking bounded `espeak-ng` / `espeak` / `spd-say` queue with English and Hindi announcements (`"I need water."` / `"मुझे पानी चाहिए"`, `"Someone is coming"` / `"मदद आ रही है"`), mute/volume control, and event-ID deduplication.
- **Themes (`[T]`) & Webcam PiP (`[I]`)**: Dark, Light, and High-Contrast themes; camera status & tracking confidence HUD; optional webcam picture-in-picture (off by default in Focus4/Horizontal2).

## Safety Notice
ARGUS Assist **never** activates physical motors; wheel motion commands remain permanently `STOP` (`hardware_enabled=False`) throughout communication sessions.
