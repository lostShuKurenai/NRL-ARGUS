# NRL_ARGUS P11 Model & Algorithm Research Report

## Executive Scope & Honesty Statement
All metrics below were measured locally on the development laptop CPU (`<= 4` bounded threads) on recorded/verified datasets or deterministic evaluation suites. **Raspberry Pi 4B ARM64 on-device benchmarks, live multi-person webcam trials, and genuine temporal sequence collection remain pending** until hardware is connected. No experimental V3/V4 model was auto-promoted over verified V2 defaults.

---

## 1. GazeNet Architecture Research (Bounded CPU Subset)
- **Dataset**: Official verified `MPIIFaceGaze.zip` (`15` participants), **identical participant-disjoint 2,250-sample split** (`1,500` train / `300` val [`p04, p11`] / `450` test [`p00, p01, p10`]), 4 epochs, bounded 4 CPU threads (`peak_rss_mb=932.96`).
- **Temporal Annotation Audit**: `MPIIFaceGaze/Data/p00/p00.txt` frame filenames (`day01/0005.jpg`, `0030`, `0031`, `0038`...) are non-contiguous multi-day snapshots -> unsuitable for naive supervised temporal gaze training.

| Model | Params | State Size (KB) | Val Error (deg) | Test Error (deg) | CPU Latency (ms) | Uncertainty Correlation | Default Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `ARGUS-GazeNet V2` (`ds_cnn`) | 97,146 | 418.69 | 10.7546° | 10.9105° | 6.406 | N/A | **Preserved** |
| `ARGUS-GazeNet V3` (`se_ds_cnn_v3`) | 95,446 | 408.33 | 8.7439° | **8.9181°** | 4.529 (FP32) / 5.167 (INT8) | Pearson `r=0.2151` | Experimental (`promoted_as_default=False`) |

- **V3 Dynamic INT8 Quantization Parity**: `0.14674°` mean deviation vs FP32 (`229.11 KB` quantized linear/state representation vs `405.78 KB` FP32). ONNX export skipped because `onnx` is not installed in `.venv`.
- **Full-Scale GPU Training Readiness**: Separate versioned Colab V3 package generated at `exports/ARGUS_GazeNet_V3_Colab.zip` (`31,222` bytes) and `notebooks/ARGUS_GazeNet_V3_Research.ipynb`.

---

## 2. Temporal Gaze Filtering & Sequence Modeling
Evaluated on deterministic fixation + saccade + step + blink/tracking-loss benchmark (`unfiltered_static_jitter_norm = 0.01987`):

| Filter | Static Jitter (norm) | Jitter Reduction (%) | Delay (ms) | Overshoot (%) | Lost-Tracking Leaks | CPU / Step (us) |
|---|---:|---:|---:|---:|---:|---:|
| `OneEuroGazeFilter` | **0.00624** | **68.57%** | 40.0 | **2.59%** | 0 | 4.37 |
| `Kalman2DGazeFilter` | **0.00561** | **71.78%** | 200.0 | 2.69% | 0 | 74.66 |
| `AdaptiveEMAFilter` | 0.00781 | 60.68% | 40.0 | 4.00% | 0 | 2.23 |
| `VelocityFixationFilter` | 0.01139 | 42.64% | 40.0 | 5.76% | 0 | 2.84 |

- **Experimental Neural Temporal Architectures**: `TinyGazeGRU` (`2,210` params, `0.584 ms` window-12 CPU) and `TinyGazeTCN` (`2,114` params, `0.217 ms` window-12 CPU) implemented alongside `TemporalSequenceRecorder`; flagged `trained_on_genuine_sequences=False` pending real sequential capture.

---

## 3. Personalized Screen Calibration (5 Regressors)
Evaluated across nonlinear 9-point fit (`24` outlier samples rejected) + independent 4-point validation (`reports/P11_PERFORMANCE_BENCHMARK.json`):
- `linear_ridge`: `0.0174` RMSE norm (`19.6 px`, `0.506°`), `100%` 4-quadrant success
- `robust_regression` (`RobustHuberScreenCalibrator`): `0.0209` RMSE norm (`24.2 px`, `0.585°`), `100%` 4-quadrant success
- `residual_personalization` (`ResidualPersonalizedCalibrator`): `0.0209` RMSE norm (`24.3 px`, `0.588°`), `100%` 4-quadrant success
- `ridge_regression` (`RidgeScreenCalibrator`): `0.0211` RMSE norm (`24.5 px`, `0.588°`), `100%` 4-quadrant success
- `learned_calibration_layer`: `0.0533` RMSE norm (`55.7 px`, `1.578°`), `91.67%` quadrant success

Supported by `CalibrationRegistry` (isolated by `(user_id, gaze_backend, camera_signature)`), `CalibrationDriftMonitor`, and `apply_user_confirmed_refinement(..., user_confirmed=True)`.

---

## 4. Hand Control Research: Hand V2 vs Experimental Motion V4 Hybrid
Evaluated on real captured participant sessions `s05_dev` (`700` samples) and reserved readonly `s06_reserved_readonly` (`700` samples) (`reports/motion_v4_evaluation.json`):

| Session | Baseline V2 Acc / Macro-F1 | V2 Raw False-Movement | V2 Gated FMR | V4 Strict Geo-Agree FMR | V4 Stop Safety | V4 Dir Recall |
|---|---|---:|---:|---:|---:|---:|
| `s05_dev` | 0.8571 / 0.8536 | 0.1433 | 0.0200 | **0.0067** | **100.0%** | 83.25% |
| `s06_reserved_readonly` | 0.9100 / 0.9101 | 0.0133 | 0.0100 | **0.0067** | **100.0%** | 82.75% |

- On `s05_dev`, Motion V4 strict geometric agreement cut raw false movements from **14.33% to 0.67%** (~**21.4x reduction**, and **3x** below V2 gated FMR) with **100% STOP safety**.
- Hand V2 dynamic INT8 benchmark (`2` CPU threads, laptop x86 estimate): `22,151` params, `86.53 KB` tensors, `0.066 ms` FP32 vs `0.1814 ms` dynamic INT8 (qint8 wrapper overhead makes FP32 faster for tiny MLPs on laptop x86), `98.44%` argmax agreement (`mean_logit_abs_diff = 0.00511`).
