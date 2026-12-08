# P16 Head Control Research (Diagnostic-Only)

**Module:** `src/eye/head_control_research.py`
**Safety Status:** **RESEARCH-ONLY — NOT INTEGRATED INTO ACTIVE MOBILITY CONTROLLER**

---

## 1. Proposed Cues Implemented for Diagnostic Extraction

`HeadControlResearchExtractor` extracts non-actuating diagnostic labels (`HeadControlCue`) from MediaPipe Face Landmarker geometry (`head_pitch_rad`, `head_roll_rad`, `avg_ear`, and `mouth_aspect_ratio` from landmarks `13, 14, 78, 308`):
- `CHIN_UP` (`head_pitch_rad >= 0.22`)
- `CHIN_DOWN` (`head_pitch_rad <= -0.22`)
- `HEAD_TILT_LEFT` (`head_roll_rad <= -0.20`)
- `HEAD_TILT_RIGHT` (`head_roll_rad >= 0.20`)
- `OPEN_MOUTH` (`mouth_aspect_ratio >= 0.35`)
- `EYES_CLOSED_2S` (`avg_ear < 0.17` sustained `>= 2.0s`)

## 2. Hard Safety & Clinical Limitations

1. **Zero Mobility Control:** `MOBILITY_INTEGRATION_ALLOWED = False` and `HeadControlDiagnostic.can_control_mobility = False`. Head gestures are NOT wired into `CentralApplicationController` or `DifferentialDriveSimulator`.
2. **Eye Closure NEVER Arms or Unlocks Mobility:** `EYE_CLOSURE_ARMING_ALLOWED = False` and `HeadControlDiagnostic.can_arm_or_unlock = False`. Prolonged eye closure can occur naturally (sleep, fatigue, resting eyes) or during medical events (syncope, seizures) and must never arm or unlock wheelchair movement.
3. **Prerequisites for Any Future Trial:** Dedicated accessibility ergonomics study, unintended head-motion rejection during wheelchair vibration/bumps, independent physical E-STOP, and clinical safety review.
