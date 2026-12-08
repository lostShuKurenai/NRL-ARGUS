# P21 Deployment & Platform Readiness Report

**Timestamp:** `2026-12-08`  
**Target Environments Assessed:** Desktop (`x86_64` Arch Linux `.venv`) and Raspberry Pi 4B (`aarch64` bundle stage verification; Pi hardware not physically connected).

---

## 1. Deployment Profile Coverage (`configs/argus_reach_profiles.json`)

All **9** profiles now load cleanly via `src.runtime.pi_runtime.list_reach_profiles()` and `load_reach_profile()`, and are wired into `scripts/run_argus.py --reach-profile <name>`:

- `desktop_integrated_webcam`, `desktop_communication_only` (`communication_only_default=True`), `desktop_mobility_sim`, `desktop_watch_replay`
- `pi4_single_device`, `pi4_mobility_sim`, `pi4_distributed_chair`, `pi4_distributed_room_watch` (`can_arm_mobility=False`)
- `companion_only`
- All `9/9` profiles enforce `physical_motors_enabled = False` (`STOP`).

---

## 2. Raspberry Pi 4B Runtime Bundle Completeness

Staged via `scripts/package_pi_deployment.py` into a clean temporary directory and verified with `verify_pi_bundle_completeness()`:

- **Included File Count:** `116` files (**`12.805 MB`** total footprint)
- **Script Inclusion:** Includes `scripts/launch_argus.sh`, `scripts/run_argus_launcher.py`, `scripts/install_raspberry_pi.sh`, `scripts/diagnose_pi_runtime.py`, and all core runtime scripts.
- **Integrity Check:** `valid: true`, `116` SHA-256 checksums verified (`0` missing files, `0` hash mismatches, `0` missing launch scripts).
- **Dependency Separation:** Desktop `.venv` (`Python 3.14.8`) left untouched; `requirements_pi.txt` (`numpy>=2.0,<3.0`, `mediapipe>=0.10.30`, `onnxruntime>=1.18.0`, CPU `torch>=2.5.0`) + `scripts/install_raspberry_pi.sh` explicitly guard `uname -m == aarch64` and `Python 3.11–3.13`.
- **Guide Created:** `docs/P25_RASPBERRY_PI_FIRST_BOOT_GUIDE.md`.

---

## 3. Master Graphical Launcher (`scripts/run_argus_launcher.py`) & Watch Evaluation

- **Tkinter Launcher (`scripts/run_argus_launcher.py`):** Exposes `9` module cards (`assist`, `drive`, `care`, `watch`, `companion`, `eye_lab`, `health`, `demo`, `tests`), probes camera nodes (`/dev/video0`, `/dev/video1`) and models (`Hand V2`, `DS-CNN ONNX`, `7/7` registry), enforces exclusive webcam conflict guard (`LauncherProcessManager.check_launch_allowed`), and never auto-arms mobility.
- **Recorded Watch Video Evaluation (`src/reach/watch.py`, `scripts/run_watch_replay.py`):** Added `RecordedMotionWatchBackend` + `evaluate_recorded_video_watch()` + Care `POST /api/watch` posting. Verified on a synthetic `.avi` clip with explicit annotations (`origin: RECORDED`, `tp=1`, `fp=0`, `precision=1.0`, `recall=1.0`, `detection_latency=0.4s`, `mobility_locked=True`) and `None` metrics when annotations are omitted. **Recorded clinical wheelchair datasets & physical Pi 4B benchmarks remain human/hardware-gated.**
