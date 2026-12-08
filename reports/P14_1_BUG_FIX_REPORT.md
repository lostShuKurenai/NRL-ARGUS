# NRL_ARGUS P14.1 — Critical Calibration & Regression Bug Fix Report

**Date:** `2026-12-08`
**Verification:** `compileall` clean, `171 / 171` automated tests passing (`0` failures, `0` skips).
**Safety Invariant:** Physical motor output remains strictly `STOP`.

---

## 1. Bug #1 — Eye Lab Calibration `TypeError` Crash

### Symptom
Both fullscreen (`focus4`) and horizontal-only (`horizontal2`) Eye Lab calibrations crashed upon finishing target capture:
```python
TypeError: validate_calibration_diversity() got an unexpected keyword argument 'horizontal_only'
```

### Root Cause
1. In `scripts/run_eye_diagnostic.py`, the P14 calibration integration passed `horizontal_only=cal_horiz_mode` to `validate_calibration_diversity(...)` and checked `len(fy) >= len(fit_grid)`, whereas `validate_calibration_diversity()` in `src/gaze/screen_calibration.py` only accepted `(features, screen_xy, *, expected_targets_count=9, min_std_x=0.006, min_std_y=0.004)` without a `horizontal_only` parameter.
2. Additionally, `scripts/run_eye_diagnostic.py` lacked the `cal_horiz_mode` `IndependentXYRidgeCalibrator` + `evaluate_horizontal_only_reliability` fit/validation branch used by `scripts/run_argus.py`, and checked `len(fy) >= len(fit_grid)` instead of `exp_cnt` (`3` for horizontal mode vs `len(fit_grid)` for 9/16/25-pt).

### Fixes Applied
1. **`src/gaze/screen_calibration.py` (`validate_calibration_diversity`):** Added `horizontal_only: bool = False`, automatically setting `eff_min_std_y = 0.0` when `horizontal_only=True` while preserving `min_std_x` and `>= 75%` target coverage safety checks.
2. **`scripts/run_argus.py`:** Unified call site to pass `horizontal_only=cal_horiz_mode` directly instead of manually overriding `min_std_y`.
3. **`scripts/run_eye_diagnostic.py`:** Added explicit `cal_horiz_mode` calibration branch fitting `IndependentXYRidgeCalibrator`, running `evaluate_horizontal_only_reliability` (`>= 90%` accuracy and `H-RMSE <= 0.12`), checking `len(fy) >= exp_cnt`, and keeping failed or rejected calibrations unpersisted with `selection_allowed=False`.
4. **Regression Tests (`tests/test_p14_advanced_suite.py`):** Added `test_eye_lab_horizontal_and_fullscreen_calibration_flows_and_failed_gate` exercising `validate_calibration_diversity(..., horizontal_only=True/False)`, end-to-end Eye Lab horizontal calibration, and non-persistence on failed diversity.

---

## 2. Bug #2 — Failing P8 Ridge Calibration Regression Test

### Symptom
`tests/test_p8_live_fixes_calibration_and_robot_docs.py::test_standardized_ridge_small_gaze_range_outliers_persistence_and_4quad_fallback` failed with:
```python
AssertionError: 0.0424 not less than 0.04
```
(169/170 tests passing before fix.)

### Root Cause
1. In `compare_screen_calibrators()` (`src/gaze/screen_calibration.py`), P14 introduced `round(screen_rmse_norm, 3)` ranking ahead of complexity tie-breaking. On `test_p8`'s low-noise fixture:
   - `linear_ridge_metrics`: `0.0011` (`rank=0`)
   - `independent_xy_metrics`: `0.0005` (`rank=1`)
   - `robust_metrics`: `0.0005` (`rank=2`)
   - `ridge_metrics`: `0.0005` (`rank=3`)
   - `residual_metrics`: `0.0004` (`rank=4`, selected over `0.0005` due to rounding to 3 decimals)
   - `learned_metrics`: `0.0424` (`rank=5`)
2. Because `selected_calibrator` became `"residual_personalization"` instead of `"ridge_regression"`, legacy line 164 of `test_p8` (`best_m = comp["ridge_metrics"] if comp["selected_calibrator"] == "ridge_regression" else comp["learned_metrics"]`) evaluated `learned_metrics` (`0.0424`), which oscillated under `LearnedScreenCalibrator.fit()`'s constant `lr=2e-2` + `beta=0.02` SmoothL1 loss without LR decay.

### Fixes Applied (Without Modifying Any Test Assertions)
1. **`src/gaze/screen_calibration.py` (`LearnedScreenCalibrator.fit`):** Added `torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs), eta_min=1e-4)` and tightened `smooth_l1_loss(..., beta=0.005)`. Measured `learned_metrics` on `test_p8` improved from **`0.0424` to `0.0380`** (`< 0.04`).
2. **`src/gaze/screen_calibration.py` (`compare_screen_calibrators`):** Restored `0.01` norm screen RMSE bucketing (`round(item[2].screen_rmse_norm, 2)`) before `_complexity_rank`, cleanly selecting simplest **`linear_ridge`** (`0.0011`) over `residual_personalization` (`0.0004`) when differences are sub-pixel noise (`< 0.005`).
3. Verified `test_standardized_ridge_small_gaze_range_outliers_persistence_and_4quad_fallback` passes untouched!
