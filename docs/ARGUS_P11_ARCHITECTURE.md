# NRL_ARGUS P11 Software Architecture

## 1. Platform Overview
NRL_ARGUS is organized as a modular offline-first assistive robotics platform separating **Communication (`ARGUS Assist`)**, **Caregiver Monitoring (`ARGUS Care`)**, **Simulated Mobility (`ARGUS Simulator V2`)**, **Eye & Hand Intelligence**, and **Hardened Core Runtime**:

- **Entrypoint (`scripts/argus_launcher.py` & `scripts/install_desktop_launcher.py`)**: Single CLI launcher (`assist`, `mobility`, `care`, `eye-lab`, `hand-lab`, `collect-eye`, `diagnostics`, `config`, `demo`) with hardware-aware `--profile desktop|pi`.
- **Hardened Core Runtime (`src/runtime/core_runtime.py`, `src/runtime/app_state.py`, `src/runtime/pi_runtime.py`)**:
  - `WorkloadSchedulePolicy` disables unneeded heavy pipelines (`COMMUNICATION` pauses hand pipeline; `MOBILITY_SIM` isolates gaze completely; `--profile pi` enforces `num_threads=2`, `12 Hz` base rate, thermal throttling below `8 Hz` at `>= 75°C`).
  - `validate_all_artifacts()` inspects PyTorch checkpoints (including NaN/Inf tensor checks), MediaPipe `.task` bundles, calibration JSONs, and deployment configs without crashing on missing or corrupted files.
  - `HardenedRuntimeSupervisor` wraps subsystem steps with consecutive-failure isolation, cooldowns, structured JSON logging (`StructuredJsonFormatter`), and unyielding `physical_motor_command="STOP"` enforcement.

## 2. Eye & Vision Intelligence Pipeline (`src/gaze/`)
1. **Vision V2 Signal Quality & Multi-Backend Orchestration (`src/gaze/vision_v2.py`)**:
   - Evaluates per-frame `GazeQualityAssessment` (face detection, eye occlusion, blink, excessive head yaw/pitch, Laplacian blur/sharpness, illumination bounds, optional cross-backend disagreement, and backend calibration compatibility).
   - Enforces separate calibrations per gaze backend (`fusion_enabled=False` by default unless calibrated together) and freezes cursor cleanly rather than jumping on blink/occlusion/blur.
2. **Temporal Gaze Research (`src/gaze/temporal.py`)**:
   - Real-time filters: `AdaptiveEMAFilter`, `OneEuroGazeFilter`, `Kalman2DGazeFilter`, `VelocityFixationFilter`.
   - Pi-ready experimental neural architectures (`TinyGazeGRU`: `2,210` params; `TinyGazeTCN`: `2,114` params) + `TemporalSequenceRecorder` for future live sequence capture (`trained_on_genuine_sequences=False` on sparse MPIIFaceGaze snapshots).
3. **Personalized Adaptive Calibration (`src/gaze/screen_calibration.py`, `src/gaze/calibration_registry.py`)**:
   - 5 interchangeable screen regressors: `LinearRidgeScreenCalibrator`, `RidgeScreenCalibrator`, `RobustHuberScreenCalibrator` (IRLS), `ResidualPersonalizedCalibrator`, and `LearnedScreenCalibrator`.
   - Persistent `CalibrationRegistry` keyed by `(user_id, gaze_backend, camera_signature)`.
   - `CalibrationDriftMonitor` and explicit `apply_user_confirmed_refinement(..., user_confirmed=True)` (never silently overwrites calibrations).
4. **Experimental GazeNet V3 (`src/gaze/gaze_net_v3.py`) & Colab V3 Package**:
   - `ARGUSGazeNetV3` (`se_ds_cnn_v3`, `95,446` params, `408.33 KB` state): shared Squeeze-and-Excitation eye encoder, binocular interaction vector `[eL, eR, |eL-eR|, geom_emb]`, geometry prior + residual yaw/pitch head + heteroscedastic uncertainty `log_var`.
   - Separate versioned Colab research package at `exports/ARGUS_GazeNet_V3_Colab.zip` and `notebooks/ARGUS_GazeNet_V3_Research.ipynb` (V2 Colab package remains untouched).

## 3. Hand & Motion V4 Pipeline (`src/hand/`)
- **Preserved Production Baseline**: `models/hand_v2/hand_mlp_v2_selected.pt` (`22,151` params, `104D` feature schema, `91.0%` reserved single-participant session accuracy).
- **Experimental Motion V4 Hybrid (`src/hand/motion_v4.py`)**:
  - Corrects selfie mirroring cleanly, adds out-of-distribution (OOD) palm span guard, geometry plausibility check, `TinyHandTemporalTCN`, `HandSequenceCollector`, immediate `STOP`/E-STOP priority, and disagreement-to-`STOP` safety gating.

## 4. Safety & Separation of Concerns
- Physical actuation stays strictly `STOP` (`DryRunMotorDriver`, `hardware_enabled=False`) across all modes.
- Caregiver IoT (`src/iot/protocol.py`, `src/iot/dashboard.py`) only communicates status/requests over LAN/localhost and returns `403 Forbidden` on `/api/motor`.
