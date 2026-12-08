# NRL_ARGUS P12 Architecture — Adaptive Intelligence, Reliability & Deployment Engineering

## 1. Platform Summary & Safety Invariants
NRL_ARGUS separates patient communication (**ARGUS Assist**), caregiver monitoring (**ARGUS Care**), and simulated differential-drive mobility (**ARGUS Simulator V2**) behind a hardened runtime core:
- **Eye Gaze:** screen cursor and caregiver communication ONLY.
- **Hand Gestures:** 2D virtual wheelchair simulator ONLY (`DISARMED` at startup; requires `[K]` arming).
- **Physical Actuation:** strictly disabled (`DryRunMotorDriver`, `hardware_enabled=False`, `physical_motor_command="STOP"` across all modules; software E-STOP does not replace physical NC E-STOP hardware).
- **No Human-Rider Testing:** software simulation and bench/desktop verification only.

## 2. Core Modules
- **Versioned Gaze Model Registry (`src/gaze/model_registry.py`, `configs/gaze_model_registry.json`):**
  - Tracks `geometric_canthal_v3`, local `gazenet_ds_cnn_stage_b`, Colab `gazenet_ds_cnn_full`, Colab `gazenet_mobilenetv3_full`, optional ONNX variants, and experimental `hybrid_gaze_v2`.
  - Enforces SHA-256 verification, strict architecture/shape checks, rollback, and **no silent neural-to-geometric switching**.
- **Safe Deployment ZIP Importer (`src/gaze/importer.py`):**
  - `import_deployment_zip_to_registry()` unpacks into temporary staging, rejects unsafe paths or `.pkl`/`.pickle` artifacts, verifies `nrl_argus_gazenet_ckpt_v1` tensor shapes (`64x96` crops + `8D` geometry) and forward pass, verifies ONNX parity when `onnxruntime` is available, and prevents accidental overwrites.
- **Personalized Adaptive Calibration (`src/gaze/screen_calibration.py`, `src/gaze/calibration_registry.py`):**
  - Supports **5, 9, 16, and 25-point** grids (`get_screen_calibration_targets`), randomized presentation, off-grid validation targets, MAD outlier filtering, window aspect-ratio compatibility (`is_calibration_compatible_with_window`), per-user/per-backend/per-camera isolation, drift monitoring (`CalibrationDriftMonitor`), and a `MIN_MLP_CALIBRATION_SAMPLES=36` guard on `LearnedScreenCalibrator`.
- **Temporal Stabilization (`src/gaze/temporal.py`):**
  - Compares `AdaptiveEMAFilter`, `OneEuroGazeFilter`, `Kalman2DGazeFilter`, and `VelocityFixationFilter` across 7 metrics (`static_jitter_px`, `target_acquisition_ms`, `overshoot_pct`, `settling_time_ms`, `tracking_recovery_ms`, `false_dwell_activations`, `end_to_end_selection_ms`), plus `FixationDetector` and blink/occlusion holds.
- **Confidence-Aware Hybrid Gaze (`src/gaze/vision_v2.py`):**
  - Combines DS-CNN, MobileNetV3, and geometric estimates in canonical space with quality diagnostics (sharpness, illumination, pose, landmark quality, calibration residual, temporal consistency, disagreement heuristic — explicitly *not* calibrated uncertainty) and Pi secondary-backend decimation/load shedding.
- **Hand Gesture Reliability (`src/hand/model.py`, `src/hand/motion_v4.py`):**
  - Preserves Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`, `104D` schema, single-participant `p001` `91.0%` on `s06` — NOT cross-user accuracy) alongside experimental `ARGUSMotionV4Hybrid` (MLP + geometric agreement + OOD palm span + hysteresis + 1-frame `40 ms` `STOP`/`E-STOP` priority).
- **Embedded Optimization (`src/runtime/pi_runtime.py`, `src/runtime/pi_optimizer.py`):**
  - Bounded `LatestFrameSlot`, separate hand/eye scheduling, thermal & latency frequency adaptation, `warmup_models()`, `create_onnx_cpu_session()` (`CPUExecutionProvider`, thread caps, graph opt), and laptop-only FP32 vs dynamic INT8 parity checks.
