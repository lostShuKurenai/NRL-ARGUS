# P21.1 Gaze Selection, Layout Validation & Calibration Wizard Validation Report

**Authoritative Validation Scope:** Code inspection of `src/gaze/screen_calibration.py`, `src/iot/patient_ui.py`, `src/runtime/unified_ui.py`, `scripts/run_argus.py`, and automated tests in `tests/test_p21_1_live_integration.py` + full `211/211` regression suite.

---

## 1. Layout-Specific Calibration Validation Rules (`src/gaze/screen_calibration.py`)

Thresholds remain strict (continuous RMSE `<= 0.070`, angular proxy `<= 4.0°`, selection hit rate `>= 75%`, 4-quadrant / horizontal accuracy `>= 90%`):

| Calibration Outcome | `FOCUS_4` (2x2) | `HORIZONTAL_2` (2-col, Pages 1–6) | `PAGINATED_9` (3x2 + Nav) | `GRID_9` (3x3 Experimental) |
| :--- | :---: | :---: | :---: | :---: |
| **`CONTINUOUS_CURSOR`** (`RMSE <= 0.070`, `hit >= 75%`) | Approved | Approved | Approved | Approved (`>=9` fit pts) |
| **`PAGINATED_9_VALIDATED`** (`>= 85%` on 3-col+nav zones, `RMSE <= 0.11`) | If `quad >= 90%` | If `horiz >= 90%` | Approved | **Blocked** |
| **`DISCRETE_4_QUADRANT`** (`>= 90%` on 4 corners, corner snapping) | **Approved (`focus4` only)** | If `horiz >= 90%` | **Blocked** | **Blocked** |
| **`HORIZONTAL_ONLY`** (`>= 90%` L/R, `H-RMSE <= 0.12`) | **Blocked** | **Approved** (all 9 requests + `Rest Eyes`) | **Blocked** | **Blocked** |
| **`DIAGNOSTIC_ONLY`** (`< 90%`) | **Blocked** | **Blocked** | **Blocked** | **Blocked** |

---

## 2. Verified 8-Step Gaze Selection & Dwell Pipeline

Tested in `tests/test_p21_1_live_integration.py::test_gaze_dwell_to_confirm_cancel_to_care_ack_reply_and_companion` (`DWELL_PRESETS_S = (1.0, 1.5, 2.5)`):

1. Dwell accumulates monotonically across valid `ACTIVE` frames (`step_cursor` preserves `hovered_label` and `candidate_label` inside tile + hysteresis `0.025`).
2. `BLINK_HOLD` pauses dwell cleanly without losing progress; `TRACKING_LOST` or off-tile saccade resets `dwell_elapsed_s = 0.0` immediately; confidence `< 0.45` never advances dwell.
3. Completing `dwell_seconds` transitions `buttons` strictly to giant 50%-width **`CONFIRM: <Label>`** and **`Cancel`** targets (with `0.60s` rearm cooldown preventing accidental double triggers).
4. Second deliberate dwell transmits **exactly one** request to `CaregiverDashboardServer` (`/api/requests`), updates HUD status (`PENDING` -> `ACKNOWLEDGED` -> `RESOLVED`), and triggers bilingual reply banner & `SpeechQueueService`.

---

## 3. Fullscreen Calibration Wizard & Weak-Region Targeted Recalibration

- Implemented fullscreen `render_calibration_target_overlay()` (top guidance strip: Tracking + Lighting luma + Head pose, animated pulsing bullseye, settle vs capture phase badge, sample count arc) and `render_calibration_summary_overlay()` (2x2 color-coded quadrant RMSE tiles, layout compatibility matrix, pass/fail explanation, and `[Enter]`/`[T]`/`[H]`/`[C]`/`[M]` controls).
- Implemented `select_weak_region_recalibration_targets(weak_regions)` targeting quadrants exceeding `0.085` RMSE + center anchor `(0.50, 0.50)` without discarding healthy baseline points (`cal_targeted_weak=True`).
- Physical Raspberry Pi `aarch64` displays and live human operator calibration trials remain user-gated.
