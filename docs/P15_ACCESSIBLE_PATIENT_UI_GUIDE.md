# ARGUS Assist V3 — Accessible Patient UI Guide (`docs/P15_ACCESSIBLE_PATIENT_UI_GUIDE.md`)

## 1. Supported Patient Requests (9 Intents + Legacy Aliases)

ARGUS Assist V3 (`src/iot/patient_ui.py`) supports all 9 patient requests natively alongside P14 backward-compatible labels (`Meal`, `Washroom`, `Medicine request`, `Assistance`, `Repositioning`, `Emergency help`):

| Primary Request | Hindi / Romanized Sublabel | Priority | Notes |
|---|---|---|---|
| `Help` | `Madad / मदद` | Urgent (`HIGH`) | Triggers `HELP_REQUEST` in `SafetyEventSupervisor` |
| `Pain` | `Dard / दर्द` | Urgent (`HIGH`) | Triggers `PAIN_REQUEST` in `SafetyEventSupervisor` |
| `Water` | `Pani / पानी` | Routine | Hydration request |
| `Food` | `Bhojan / भोजन` | Routine | Nutrition request |
| `Toilet` | `Shauchalay / शौचालय` | Routine | Reuses accessible washroom icon |
| `Medicine` | `Dava / दवा` | Routine | Caregiver notification only (no auto-dispense) |
| `Yes` | `Haan / हाँ` | Quick reply | Crisp green checkmark pictogram (`assets/pictograms/yes.png`) |
| `No` | `Nahi / नहीं` | Quick reply | Crisp red cross pictogram (`assets/pictograms/no.png`) |
| `Family` | `Parivar / परिवार` | Routine | Crisp family pictogram (`assets/pictograms/family.png`) |

---

## 2. Layouts & Gaze Reliability Guardrails

- **`focus4` (Default)**: 4 large quadrant tiles (`Water`, `Food`, `Washroom`, `Help`) covering >90% screen area with modal `CONFIRM` / `Cancel` tiles.
- **`horizontal2`**: 2-tile left/right pages (`HORIZONTAL_PAGES`) for reliable horizontal-only gaze even when vertical eye accuracy is coarse.
- **`paginated9`**: Accessible 3-page layout presenting all 9 patient requests (`3` wide tiles per page + `Next Page` + `Rest Eyes`) with `[N]` / `[P]` scan controls.
- **`grid9` (Experimental, Guarded)**: 3x3 grid of all 9 requests. Gaze selection on `grid9` is **strictly blocked** unless `experimental_grid9_calibrated=True` from >=9-point continuous calibration; 4-quadrant calibration (`<=4` points) **never** unlocks `grid9`.

---

## 3. Fatigue Prevention, Dwell & Bilingual Voice

- **Dwell Presets (`DWELL_PRESETS_S`)**: `1.0s`, `1.5s`, `2.5s` via `[D]` or `set_dwell_preset(...)` (fine adjustment `[`/`]` `0.5s`–`4.0s` preserved).
- **Looking-Away Reset**: Looking outside any button boundary or outside `[0, 1]` immediately resets `dwell_elapsed_s = 0.0` (while brief blinks pause progression cleanly via `BLINK_HOLD`).
- **Rest Eyes Mode (`[Z]`)**: Disables gaze selection cleanly and dims the canvas with an accessible notice. Gaze cannot exit Rest Eyes; resume only via non-gaze triggers (`[Z]`, `Space`, keyboard/UI button, or caregiver `/api/patient/resume_rest`).
- **Offline Bilingual Voice (`src/reach/speech.py`)**: Uses a bounded worker thread (`SpeechQueueService`) probing offline `espeak-ng` (including Hindi `hi` voice), `espeak`, or `spd-say`, announces request confirmations plus `"Someone is coming"` on caregiver acknowledgement, supports mute & volume controls, and suppresses repeated announcements within cooldown.
- **Themes & PiP**: Dark / Light / High-Contrast (`[T]`), optional webcam PiP (`[I]`), and explicit calibration & tracking indicators.
