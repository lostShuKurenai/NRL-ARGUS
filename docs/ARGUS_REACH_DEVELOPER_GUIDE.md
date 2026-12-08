# ARGUS Reach Developer Guide

## Repository Structure
- `src/camera/`, `src/eye/`, `src/gaze/`, `src/hand/`: Vision capture, MediaPipe Face/Hand landmarks, DS-CNN ONNX & geometric gaze, Hand V2 104D MLP, experimental `reach_vocabulary.py`, and research-only `head_control_research.py`.
- `src/fusion/`, `src/control/`, `src/sim/`, `src/runtime/`: Safety state machine, `DifferentialDriveSimulator`, `CentralApplicationController`, `unified_ui.py`, Pi optimizer.
- `src/iot/`: `protocol.py` (canonical 9-request schema + SQLite), `patient_ui.py` (Assist V3), `dashboard.py` (Care V3), `ui_assets.py`.
- `src/reach/`: `events.py`, `supervisor.py`, `speech.py`, `watch.py`, `companion.py`, `mqtt_transport.py`.
- `src/hardware/`: `base.py` (`DryRunMotorDriver`), `esp32_protocol.py` (`nrl_argus_uart_v1`).
- `configs/`: `default.json`, `pi4_deployment.json`, `argus_reach_profiles.json`, `gaze_model_registry.json`, `gesture_vocabulary.json`, `gesture_vocabulary_p16_reach.json`.

## Engineering Invariants & Verification
1. Always activate/use `.venv/bin/python`; avoid duplicate OpenCV wheels or system-wide installs.
2. Never overwrite `models/hand_v2/hand_mlp_v2_selected.pt`, `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`, or `configs/gaze_model_registry.json`.
3. Never transmit raw frames, landmarks, or motor commands over HTTP or MQTT.
4. Always run before committing/checkpointing:
   ```bash
   .venv/bin/python -m compileall -q src scripts tests main.py
   .venv/bin/python -m unittest discover -s tests -v
   bash -n scripts/launch_intel_demo.sh && bash -n scripts/launch_argus.sh
   ```
