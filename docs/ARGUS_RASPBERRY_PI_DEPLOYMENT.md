# ARGUS Raspberry Pi 4B Deployment Guide

## Target Environment
- Raspberry Pi 4 Model B (`4 GB` RAM, `aarch64` 64-bit Raspberry Pi OS Bookworm/Trixie)
- CPU-only inference (`threads=2`), `640x480` MJPG `buffer_size=1`, `LatestFrameSlot` dropping stale backlog.

## Staging & Verification Commands
```bash
# 1. Build lightweight runtime bundle (<25 MB, excludes datasets & training checkpoints)
.venv/bin/python scripts/package_pi_deployment.py --out-dir /tmp/nrl_argus_pi4_bundle --overwrite

# 2. On Raspberry Pi 4B (64-bit): create venv and install ARM64 dependencies
bash scripts/install_raspberry_pi.sh

# 3. Run hardware & artifact diagnostic probe
.venv/bin/python scripts/diagnose_pi_runtime.py

# 4. Launch Assist communication profile (physical motors disabled)
.venv/bin/python scripts/argus_launcher.py assist --profile pi
```

## Profile Matrix (`configs/argus_reach_profiles.json`)
Supports `desktop_integrated_webcam`, `desktop_communication_only`, `desktop_mobility_sim`, `desktop_watch_replay`, `pi4_single_device`, `pi4_mobility_sim`, `pi4_distributed_chair`, `pi4_distributed_room_watch`, and `companion_only`.
