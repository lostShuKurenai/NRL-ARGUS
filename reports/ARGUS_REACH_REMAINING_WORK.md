# ARGUS Reach Remaining Work & Hardware/User Gates

**Timestamp:** `2026-12-08T17:10+05:30`

---

## 1. Tasks Requiring Human Operator / User Input

1. **Live Human Eye Calibration & Rehearsal:** Run `bash scripts/launch_argus.sh eye-lab` or `bash scripts/launch_intel_demo.sh` with good front lighting to collect fresh 16-pt calibration profiles and verify live `focus4`, `horizontal2`, `paginated9`, `Rest Eyes`, and `espeak-ng` EN/HI speaker audibility.
2. **Multi-Participant Hand Data Collection (`p002..p010+`):** Collect consented sessions via `scripts/collect_hand_dataset.py` across diverse users, hand sizes, lighting, and `p16_reach_exp` poses (`docs/P16_MULTI_USER_DATA_COLLECTION_GUIDE.md`).
3. **Google Colab GPU Training (GazeNet V4):** Upload `exports/ARGUS_GazeNet_V4_Colab.zip` to Google Colab GPU and run the 18-cell notebook against `mpii_prepared.npz` (`docs/P16_COLAB_TRAINING_GUIDE.md`).
4. **Smartphone LAN & Web Audio Rehearsal:** Pair a physical phone on local Wi-Fi using `--lan --prompt-auth-token`, test login cookie persistence, Web Audio chimes, quick replies, and browser reconnect.
5. **30-Minute Live Human Usability Test:** Execute a timed 30-minute operator session verifying zero unintended mobility activations and gaze fatigue comfort.

## 2. Tasks Requiring Physical Hardware / Environment

1. **Raspberry Pi 4B (`aarch64`) Deployment:** Transfer `scripts/package_pi_deployment.py` bundle, install via `scripts/install_raspberry_pi.sh`, and measure actual ARM64 FPS/thermals (`docs/ARGUS_RASPBERRY_PI_DEPLOYMENT.md`).
2. **Local Mosquitto Broker & TLS Test:** Install `mosquitto` + `paho-mqtt` on the Pi hub and validate TLS + ACL enforcement over LAN (`docs/P15_MQTT_INTEGRATION_GUIDE.md`).
3. **ESP32 & Hardware Bench Testing:** Confirm motor/driver/battery specs, wire independent physical NC E-STOP, and test wheels-raised bench safety (`docs/ARGUS_HARDWARE_BENCH_TEST_PLAN.md`).

## 3. Tasks Requiring Clinical / Ethics Approval

1. Clinical sign-off on `clinician_care_plan_placeholder` before clinical deployment.
2. IRB/consent-approved wheelchair-user video clips before claiming Watch fall/seizure sensitivity or false-alarm rates.
3. Ergonomic & safety review before ever integrating `src/eye/head_control_research.py` into mobility.
