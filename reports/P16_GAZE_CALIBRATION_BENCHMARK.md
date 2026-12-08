# P16 Gaze Calibration Benchmark

**Timestamp:** `2026-12-08T16:18+05:30`
**Tool:** `scripts/run_p16_benchmarks.py`

---

## 1. Calibration Regressor Comparison (Deterministic 16-Point Fit + Independent Validation Simulation)

*Note: Table below reports synthetic deterministic multi-region calibration curves (`sigma_yaw=0.006`, `sigma_pitch=0.008`, `fit_and_cv_ms=2839.02 ms` on CPU) to compare overfitting vs simplicity tie-breaking. Live human results remain `0.1170` (`H=0.0850`, `V=0.0804`) from the preserved P14.1 `gazenet_ds_cnn_onnx` session.*

| Calibrator | Combined RMSE (norm) | Horizontal RMSE | Vertical RMSE | Mode Selected | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| `linear_ridge` (Selected by simplicity tie-break) | `0.0030` | `0.0025` | `0.0018` | `CONTINUOUS_CURSOR` | Preferred via `0.01` simplicity margin |
| `independent_xy_ridge` | `0.0020` | `0.0015` | `0.0013` | `CONTINUOUS_CURSOR` | Decoupled H/V axes |
| `ridge_regression` (Poly deg-2) | `0.0020` | `0.0015` | `0.0013` | `CONTINUOUS_CURSOR` | Nonlinear 2D fit |
| `robust_regression` (Huber) | `0.0020` | `0.0015` | `0.0013` | `CONTINUOUS_CURSOR` | Outlier resistant |
| `residual_personalization` | `0.0022` | `0.0020` | `0.0010` | `CONTINUOUS_CURSOR` | Anchor refinement |
| `learned_calibration_layer` (PyTorch MLP) | `0.0062` | `0.0024` | `0.0058` | `CONTINUOUS_CURSOR` | Highest variance under sparse points |
| `Direct2DScreenEstimator` (`combined_neural_geom`) | `0.0031` | — | — | Direct 2D | Closed-form ridge baseline |

## 2. Historical & Live Operational Calibration Findings

1. **Simplicity Gate Prevents Overfitting:** Grouped-by-target CV + `0.01` RMSE simplicity tie-breaking prevents small-sample PyTorch MLP overfitting (which previously inflated live vertical RMSE to `0.2224`).
2. **Checkpoint-Isolated Profiles:** `CalibrationRegistry` keys profiles by `(user_id, gaze_backend, camera_signature, checkpoint_sha256, screen_geometry)` so DS-CNN ONNX `1200x900` profiles never silently mix across checkpoints or window resolutions.
3. **Adaptive & Quick Recalibration:** `Calibration V5` (`src/gaze/calibration_v5.py`) supports `QuickOffsetRecalibrator` (5-anchor shift correction) and `select_adaptive_refinement_targets` for high-error screen quadrants.
