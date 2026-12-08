# NRL_ARGUS P14 — Mobility Simulator V4, Handedness & Emergency STOP Guide

**Safety Policy:** Hands control simulated wheelchair movement **ONLY** inside **Mobility Simulator (`[F2]`)** when explicitly **ARMED (`[K]`)**. Physical motors remain **`STOP`** at all times.

---

## 1. Mobility Simulator V4 Features (`scripts/run_simulator.py` & `scripts/run_argus.py`)

- **Top-Down Animated Wheelchair:** Directional heading vector, chassis footprint, seat/backrest/footrest orientation, rotating wheel spoke/tread animation synced to left/right differential wheel speed, blue-cyan gradient trajectory trail, collision guard obstacles (`[GUARD]`), distance meter (`m`), and top-right **Heading Compass Dial**.
- **Hand Skeleton & Telemetry Card:**
  - Webcam PiP renders the 21-landmark hand skeleton + `GENUINE LIVE WEBCAM` badge.
  - Telemetry HUD displays **Raw Gesture + Confidence**, **Left/Right Handedness + Confidence** (`UNKNOWN` when insufficient confidence or conflicting — never guessed), **Accepted Sim Command**, and **Movement Blocker**.

### Canonical Movement Blocker Labels
- `DISARMED` — Simulator has not been armed (`Press [K]`).
- `LOW CONFIDENCE` — Gesture probability or top-2 margin below threshold.
- `UNSTABLE GESTURE` — Awaiting `3/4` consecutive stable frames.
- `HAND TRACKING LOST` — No hand detected cleanly in camera view.
- `AMBIGUOUS HANDS` — Two or more hands visible (`hand_count > 1` -> safe `STOP`).
- `STALE COMMAND` — Frame/prediction timestamp exceeded safety timeout (`0.5s`).
- `EMERGENCY STOP LATCHED` — Emergency STOP active (`closed_fist` or `[E]`).

---

## 2. Emergency STOP Latch & Recovery Workflow

1. **Trigger:** Showing a sustained `closed_fist` (or pressing `[E]`) immediately latches **`EMERGENCY_STOP`**. Simulated speed drops to `0.0 m/s` and active command locks to `STOP`.
2. **Stays Latched:** Showing `open_palm`, `point_up`, etc. will **NOT** clear Emergency STOP. Raw gesture recognition continues updating on screen for operator visibility while movement stays strictly blocked.
3. **Persistent Emergency Banner:** Displays exact recovery steps:
   - `EMERGENCY STOP ACTIVE - RELEASE THE FIST. Movement is LATCHED at STOP.`
   - `Press verified reset [R] -> returns to DISARMED -> explicitly rearm [K] before movement.`
4. **Verified Reset (`[R]`):** Returns state strictly to **`DISARMED`** (never auto-arms movement). You must explicitly press **`[K]`** again to arm simulation.

> Note: Normal `open_palm` commands `STOP` **without** latching `EMERGENCY_STOP`, allowing smooth pause/resume while ARMED.

---

## 3. Verified Launch Commands

```bash
# Integrated Unified Application -> Press [F2] for Mobility Sim, [K] to Arm
.venv/bin/python scripts/run_argus.py --gaze-backend gazenet_ds_cnn_onnx --mode mobility

# Standalone Genuine Hand-Controlled Robot V4 (Default Hand V2)
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --checkpoint models/hand_v2/hand_mlp_v2_selected.pt

# Standalone with Experimental Motion V4 Hybrid Gate (strict geometric + palm orientation)
.venv/bin/python scripts/run_hand_simulator_live.py --mode ai --motion-v4 --checkpoint models/hand_v2/hand_mlp_v2_selected.pt

# Multi-Participant Dataset Collection (p002, p003, ...)
.venv/bin/python scripts/collect_hand_dataset.py --participant p002 --session s01
```
