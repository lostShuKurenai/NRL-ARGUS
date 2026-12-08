# NRL_ARGUS P13 Fullscreen Accessible Patient Interface Guide

**Safety Policy:** Eye gaze is strictly limited to communication and caregiver alerts (`physical_motor_command == STOP`). Movement simulation is controlled solely by hand gestures (or keyboard in diagnostic sandbox mode).

---

## 1. Supported Accessible UI Layouts

Switch layouts at startup with `--layout <mode>` or interactively at runtime by pressing **`L`**.

| Layout (`--layout`) | Description & Target Geometry | Designed For |
| :--- | :--- | :--- |
| **`focus4`** *(default in `run_argus.py`)* | Four high-contrast targets (`Water`, `Meal`/`Food`, `Washroom`, `Assistance`/`Help`) occupying **`>90%`** of usable screen area, plus a large modal **Confirm / Cancel** step and status footer. No webcam PIP or technical clutter during normal patient use. | Primary bedside gaze communication after calibration |
| **`horizontal2`** | Full-height **Left vs Right** split pages across 4 communication pairs (`Water`/`Meal`, `Washroom`/`Assistance`, `Medicine request`/`Repositioning`, `Emergency help`/`Cancel`). Eliminates vertical gaze dependence completely! | Patients/lighting setups with weak vertical eye tracking |
| **`diagnostic`** | Preserves webcam landmarks PIP, head-pose HUD, live gaze backend label, jitter (`px`), FPS, latency (`ms`), Calibration V4 diagnostics, and optional experimental overlays (`[H]`). | Live calibration checks & engineering debugging |
| **`legacy`** | Preserves P1–P12 multi-tile grid / keyboard / mobility split UI unchanged. | Regression comparison & multi-tile typing (`--full-ui`) |

---

## 2. Exact Screen Transform & Controls

- All layouts render and hit-test through the shared `DisplayViewportTransform` (`src/camera/display.py`), mapping window resize/maximize coordinates accurately back into `[0, 1]^2` normalized coordinates without coordinate drift.
- **Boundary Hysteresis & Safety Gates:**
  - `0.025` normalized boundary hysteresis prevents edge-jitter dwell resets when hovering near a tile border.
  - Natural blinks (`BLINK_HOLD < 0.45s`) pause dwell accumulation without wiping progress; sustained closure/loss (`TRACKING_LOST`) resets dwell immediately to `0.0s`.
  - Low-confidence frames (`confidence < 0.45`) freeze dwell progression without triggering selections.
  - Confirmed alerts trigger TTS/IoT (`PENDING` -> `ACKNOWLEDGED` in ARGUS Care) with a `0.60s` post-trigger re-arm guard.

### Key Keyboard Controls
- **`C`**: Start/re-run interactive Calibration V4 (`IndependentXYRidge`, grouped CV, quality/spacing filters, SHA-256 isolated registry)
- **`L`**: Cycle `focus4 -> horizontal2 -> diagnostic -> legacy`
- **`N` / `P`**: Step to next horizontal page (`horizontal2`) / toggle auto-scan
- **`Space`**: Switch Communication / Simulated Mobility tabs (when not in locked `communication-only` mode)
- **`Q` / `Esc`**: Safe exit (forces physical `STOP`)
