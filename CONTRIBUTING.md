# Contributing to NRL_ARGUS

Thank you for helping improve **NRL_ARGUS** — an experimental assistive communication and simulated wheelchair-control research platform.

## 1. Mandatory Engineering & Safety Rules

1. **Physical Motor Invariant:** All contributions must preserve **`STOP`** as the physical motor default (`DryRunMotorDriver` / `SerialESP32MotorDriver(hardware_enabled=False)`). Pull requests adding live actuator driving or automatic arming will be rejected.
2. **Preserve Production Checkpoints & Registries:** Do not overwrite `models/hand_v2/hand_mlp_v2_selected.pt`, `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`, `configs/gaze_model_registry.json`, or `models/MODEL_MANIFEST.json` hashes without separate benchmark + parity + safety validation.
3. **Never Commit Sensitive or Restricted Data:**
   - No `.venv/`, `.venv_pi/`, `__pycache__/`, `.db` files, `.log` files, screenshots, raw webcam captures, `data/` participant files, calibration profiles, tokens, keys, or `MPIIFaceGaze`-derived weights in Git commits.
4. **Honest Metrics Only:** Distinguish model inference latency on MPIIFaceGaze / Ryzen 5 from full end-to-end live human trials or Raspberry Pi 4B `aarch64` hardware runs. Never fabricate skipped test passes or ARM64 results.

## 2. Development Setup

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/NRL-ARGUS.git
cd NRL-ARGUS
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_models.py --download
```

## 3. Required Pre-PR Checks

```bash
python -m compileall -q src scripts tests main.py
bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh scripts/install_raspberry_pi.sh
python -m unittest discover -s tests -v
```

For public GitHub CI parity without local binary weights, verify all core unit/safety/architecture tests pass cleanly (`public_ci` job in `.github/workflows/ci.yml`), and verify `grep -rn "/home/" src/ scripts/ configs/` returns no hardcoded user home directories.
