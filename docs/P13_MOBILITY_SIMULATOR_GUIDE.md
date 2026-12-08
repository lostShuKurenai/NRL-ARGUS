# NRL_ARGUS P13 Mobility Simulator V3 Guide

**Safety Policy:** Physical motor actuation remains **hard-disabled (`STOP`)** (`DryRunMotorDriver`, `SerialESP32MotorDriver(hardware_enabled=False)`). Hand gestures drive **simulated** kinematics only.

---

## 1. Visual & Kinematic Enhancements (V3)

- **Top-Down Animated Wheelchair Canvas (`scripts/run_simulator.py`):**
  - Oriented wheelchair chassis with rear backrest, front footrest plates, caster forks, directional heading chevron, and **rotating/glowing differential wheels** driven by left/right wheel angular velocity.
  - **Time-graded trajectory trail** and cumulative **`distance_traveled_m`** odometer (`SimulatorState.distance_traveled_m`).
  - **Obstacle & Collision Guard Visualization:** Highlights active obstacle proximity halos, **`[GUARD]`** flash banners, and immediate velocity halt on predicted collision.
- **21-Point Webcam Skeleton PIP (`annotate_live_webcam_preview`):**
  - Displays clean hand landmarks in the corner preview when running in AI webcam mode.
- **Raw Gesture vs Accepted Command Separation:**
  - Displays `Raw Gesture` (classifier raw class + confidence) separately from `Accepted Command` (`FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`, `STOP`) and `Safety Reason` (e.g. `estop_latched`, `multi_hand_ambiguity_stop`, `disarmed_stop`, `hysteresis:2/3`, `obstacle_guard`).

---

## 2. Hand Models & Safety Invariants

- **Default Production/Baseline Hand Classifier:** `Hand V2` (`models/hand_v2/hand_mlp_v2_selected.pt`, verified `91.00%` on single-participant `p001` `s06`). Cross-user generalization (`p002`/`p003`) remains unmeasured and required before multi-patient deployment.
- **Experimental Motion V4 (`--motion-v4`):** Combines `Hand V2` MLP + canonical optical `mirror_correct_landmarks` (`camera_mirrored` flag) + palm-span OOD bounds + geometric agreement + temporal `open_palm` (`40ms`) instant STOP and `closed_fist` (`40ms`) latched E-STOP.
- **Multi-Hand Ambiguity & Tracking-Loss Safety:** Both `HandGestureClassifier` and `ARGUSMotionV4Hybrid` immediately output `STOP` if `hand_count > 1`, landmarks disappear (`NO_HAND`), frames go stale (`> 0.40s`), or palms fall out of bounds.

---

## 3. Launch Commands

```bash
# Live webcam hand simulator (Hand V2 default)
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt

# Live webcam hand simulator with experimental Motion V4 safety gate
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt --motion-v4

# Standalone keyboard / preset course simulator (room / corridor / slalom)
.venv/bin/python scripts/run_simulator.py --mode keyboard --preset room
```
