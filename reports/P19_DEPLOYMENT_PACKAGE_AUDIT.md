# P19 Pi Deployment Package Audit

**Timestamp:** `2026-12-08T16:55+05:30`
**Packager:** `scripts/package_pi_deployment.py`

---

## 1. Package Verification (`verify_pi_bundle_completeness`)

- **Includes:** `main.py`, `requirements_pi.txt`, `src/`, `assets/pictograms/`, `configs/` (`default.json`, `pi4_deployment.json`, `argus_reach_profiles.json`, `gesture_vocabulary.json`, `gesture_vocabulary_p16_reach.json`, `gaze_model_registry.json`), all documented launch scripts (`argus_launcher.py`, `run_argus.py`, `run_companion.py`, `run_dashboard.py`, `run_eye_diagnostic.py`, `run_hand_simulator_live.py`, `run_pi_deployment.py`, `run_simulator.py`, `run_watch_replay.py`, `diagnose_pi_runtime.py`, `install_raspberry_pi.sh`), and selected models (`face_landmarker.task`, `hand_landmarker.task`, `hand_mlp_v2_selected.pt`, `argus_gazenet_best.onnx`, calibrated profiles).
- **Excludes:** `data/`, `.venv/`, `.git/`, `exports/`, `models/gaze_net_exp/`, `models/gaze_net_v3/`, `models/hand_v3/`, `models/gaze_net/mobilenetv3_full/`, `models/gaze/backups/`.
- **Integrity:** Generates `PI_RUNTIME_MANIFEST.json` with per-file SHA-256 checksums, verifies `< 25 MB` footprint, confirms zero missing launch scripts, and enforces `"physical_motor_output": "STOP"`.
