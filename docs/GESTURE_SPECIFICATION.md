# NRL_ARGUS — Gesture Vocabulary, Feature & Safety Specification (P2.2)

- **Project:** NRL_ARGUS
- **Phase:** P2.2 (Design & Specification Only — `movement_commands_enabled: false`)
- **Config Source:** `configs/gesture_vocabulary.json` (`schema_version: p2_2_gesture_vocab_v1`)

---

## 1. Existing Label Audit Summary

| File | Existing Labels / Mapping | Status |
| :--- | :--- | :--- |
| `src/hand/base.py` | `OPEN_PALM`, `CLOSED_FIST`, `THUMB_UP`, `THUMB_DOWN`, `POINT_LEFT`, `POINT_RIGHT`, `NO_HAND`, `UNKNOWN` | Extended with `POINT_UP`, `POINT_DOWN`, `OTHER_HAND`; legacy `THUMB_UP`/`THUMB_DOWN` preserved for backward compatibility. |
| `src/fusion/engine.py` | `OPEN_PALM->STOP`, `CLOSED_FIST->E-STOP`, `THUMB_UP->FORWARD`, `THUMB_DOWN->BACKWARD`, `POINT_LEFT->LEFT`, `POINT_RIGHT->RIGHT` | Existing safety behavior preserved; future P3 classifier migration will switch `FORWARD`/`BACKWARD` to `POINT_UP`/`POINT_DOWN` once approved. |
| `Eyes_hand_gestures(1).ipynb` / `eyes_hand_gestures.py` | `HAND_CLASSES` (7, includes `no_hand`), `REAL_CLASSES` (6), desktop cursor mappings | Superseded by wheelchair safety mappings; notebook/script kept untouched. |

---

## 2. Provisional Navigation & Safety Gesture Vocabulary

| Label | Command | Trainable? | Role & Safety Classification |
| :--- | :--- | :--- | :--- |
| `OPEN_PALM` | `STOP` | Yes | Intentional immediate stop; overrides gaze steering (`hand_stop_priority`). |
| `CLOSED_FIST` | `STOP` (E-STOP) | Yes | Latching emergency STOP; blocks movement until explicit reset. |
| `POINT_UP` | `FORWARD` | Yes | Forward motion (requires armed state + temporal confirmation in future phases). |
| `POINT_LEFT` | `LEFT` | Yes | Left turn (subject to locked unmirrored camera convention). |
| `POINT_RIGHT` | `RIGHT` | Yes | Right turn (subject to locked unmirrored camera convention). |
| `POINT_DOWN` | `BACKWARD` | Yes | **Simulation only** (`hardware_allowed: false` due to rear occlusion & mobility). |
| `OTHER_HAND` | `STOP` | Yes (Provisional) | Background/negative class for resting hands, adjusting glasses, holding items, transitions. |
| `UNKNOWN` | `STOP` | **No** | Rejection outcome (low softmax confidence, narrow top-2 margin, or invalid features). |
| `NO_HAND` | `STOP` | **No** | Missing-input programmatic state when 0 hands detected; **never** a zero vector. |

### Ergonomic, Mobility & Risk Evaluation

1. **`OPEN_PALM` (`STOP`):** High visual distinguishability (all 5 digits extended); easy for most users; bilateral; low rotation sensitivity; no mirroring ambiguity; low accidental risk (false positives safely trigger `STOP`).
2. **`CLOSED_FIST` (Latching E-STOP):** Distinct from pointing/open palm; fast panic clench; bilateral; low mirroring sensitivity. Moderate overlap with a relaxed/semi-closed resting hand; mitigated by latching into safe `STOP` rather than movement and requiring deliberate reset.
3. **`POINT_UP` (`FORWARD`):** Distinct vertical index vector; bilateral; no horizontal mirroring ambiguity. Sensitive to extreme forward pitch toward camera; moderate overlap with casual pointing or counting "one". Requires intentional arming + dwell confirmation before movement.
4. **`POINT_LEFT` / `POINT_RIGHT` (`LEFT` / `RIGHT`):** Distinct horizontal index vectors; high mirroring ambiguity if preview vs. raw frames differ. **Convention lock:** `camera_mirrored: false` on `OpenCVCamera`; horizontal flip augmentation must NEVER be applied without swapping `point_left` ↔ `point_right` and `Left` ↔ `Right` handedness.
5. **`POINT_DOWN` (`BACKWARD`, Simulation Only):** Geometrically clear when wrist is elevated, but wrist pronation/downward flexion is fatiguing or infeasible for users with limited mobility, fingers can self-occlude toward the lap, and reversing without rear obstacle sensors is unsafe. Kept simulation-only.
6. **`OTHER_HAND` (Negative Class Recommendation):** Strongly recommended as a trainable 7th class. Without an explicit negative class, a closed-set 6-class classifier forced to pick among movement/stop labels on everyday hand poses relies purely on softmax thresholding, which is brittle under domain shift.

---

## 3. Separate Communication Mode (Non-Movement)

Movement commands and assistive communication requests must **never** share an active state:

- **Mode Isolation:** The system operates in `NAVIGATION` or `COMMUNICATION` mode (switched via deliberate hold/confirm gesture or future blink/UI toggle).
- **Mandatory Lock:** While `COMMUNICATION` mode is active, wheelchair output is **locked to `STOP`** (`wheelchair_command_during_communication: STOP`).
- **Initial Communication Intents:** `water`, `food`, `medicine`, `assistance`, `reposition_comfort`, `clear_alert`.
- **Selection Safety:** Communication prompts require a two-step highlight + confirm (or eye-blink confirmation) in a future phase so casual hand motion does not spam alerts.

---

## 4. Feature Representation Design (`v1` Baseline vs. `v2` Proposal)

### Baseline Preserved: `v1_wrist_l2_63d` (Implemented in `src/hand/features.py`)
- **Translation invariance:** Wrist landmark `0` shifted to `(0, 0, 0)`.
- **Scale invariance:** Divided by max L2 Euclidean distance from wrist (`<= 1e-6` rejected as invalid).
- **Direction preservation:** No wrist-rotation alignment, preserving `POINT_UP`, `POINT_DOWN`, `POINT_LEFT`, `POINT_RIGHT`.
- **Known Limitations:**
  1. **4:3 Aspect Ratio Distortion:** MediaPipe `(x, y)` are normalized independently to image width (`640`) and height (`480`), whereas `z` is scaled roughly to `x`. Equal physical vertical and horizontal displacements differ by `480/640 = 0.75` in raw `(x, y)`.
  2. **Non-metric `z` Depth:** MediaPipe `z` is monocular relative depth (noisier than `x, y`), not physical meters.
  3. **Left/Right Asymmetry & Handedness Noise:** Left/right hands mirror thumb/pinky geometry; P2.1 Stage 3 showed `42/580` right-handedness predictions during an expected left-hand stage.

### Proposed Future Schema: `v2_isotropic_geom_86d` (Deferred to P3 Implementation)
1. **Isotropic Aspect-Corrected 3D Coordinates (`63` dims):** Scale `(x * w/w, y * h/w, z)` before wrist-centering and L2 normalization (preserves true 2D angles on 640×480 while retaining directional orientation).
2. **Fingertip-to-Wrist Normalized Distances (`5` dims):** L2 distances for landmarks `{4, 8, 12, 16, 20}` normalized by palm/max scale.
3. **Finger Joint Flexion Cosines (`10` dims):** Cosine of adjacent bone angles at MCP and PIP joints across all 5 fingers (captures finger extension vs. fist curl invariant to hand tilt).
4. **Index Finger Unit Direction Vector (`3` dims):** Normalized vector `(landmark[8] - landmark[5])` explicitly representing pointing direction (`UP`/`DOWN`/`LEFT`/`RIGHT`).
5. **Palm Normal Unit Vector (`3` dims):** Normalized cross product `(landmark[5] - landmark[0]) × (landmark[17] - landmark[0])` representing palm orientation relative to camera.
6. **Handedness Encoding (`2` dims, optional one-hot `[is_left, is_right]`):** Evaluated with ablation against geometry-only `[84]` dims because MediaPipe handedness flipped occasionally in P2.1 Stage 3.

---

## 5. Future Safety Requirements (Pre-Actuation)

Before any classifier or hardware integration in later phases, the control stack must enforce:
1. **Intentional Arming:** System boots disarmed (`STOP`); movement requires an explicit arming action (e.g., deliberate `OPEN_PALM` hold or UI arm switch) and disarms on E-STOP or prolonged `NO_HAND`.
2. **Temporal Gesture Confirmation:** A movement gesture must persist across `N` consecutive valid frames (e.g., `5–8` frames / `~170–270 ms` dwell) before transitioning out of `STOP`.
3. **Confidence & Margin Gating:** Both `max_prob >= min_confidence` and `(top1_prob - top2_prob) >= min_margin` required; failures map to `UNKNOWN -> STOP`.
4. **Immediate `STOP` on Missing/Stale Input:** Any `NO_HAND`, invalid frame, or command age `> command_timeout_s` immediately drops to `STOP` (no coasting).
5. **Cross-Modal Conflict Rejection:** Any disagreement between hand gesture and eye/gaze direction resolves to `STOP`.
6. **Independent Physical E-STOP:** A dedicated hardware kill switch inline with motor power/enable lines, independent of Python/USB/ESP32 software.
7. **Hardware Watchdog:** Microcontroller (ESP32) must default to `STOP` on boot and halt motors if valid heartbeat packets cease within `<= 250–500 ms`.
8. **Mode Isolation:** `COMMUNICATION` mode unconditionally locks movement output to `STOP`.
