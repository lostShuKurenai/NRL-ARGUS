# P17 ARGUS Watch — Safety Monitoring Research Plan (`docs/P17_SAFETY_MONITORING_RESEARCH_PLAN.md`)

## 1. Scope & Non-Diagnostic Safeguards

`src/reach/watch.py` establishes the clean P15 monitoring contract (`WatchMonitorBackend`, `ARGUSWatchMonitor`, `ReplayWatchBackend`, `UnavailablePoseBackend`):
- Emits only **conservative assistive cues** (`POSSIBLE_FALL`, `POSSIBLE_SEIZURE`, `NO_RESPONSE`, `CAMERA_BLOCKED`, `CAMERA_OFFLINE`, `UNAVAILABLE`).
- **Never diagnoses seizures**, **never classifies general stillness/sleep as unconsciousness** (`patient_inactivity_only=True` suppresses alerts), and surfaces explicit `SIMULATED` badges for replay/mock tests.

---

## 2. Camera Quality & Obstruction Gate

Implemented in `assess_frame_obstruction(...)`:
- Missing/empty feed -> `CAMERA_OFFLINE`.
- Dark/covered lens (`mean < 10.0` & `std < 3.5`) or flat uniform blocked frame -> `CAMERA_BLOCKED`.
- Updates `ModuleHealthRegistry` (`ARGUS Watch`) and notifies `SafetyEventSupervisor` immediately so caregivers know room visibility is degraded.

---

## 3. P17 Research Roadmap (Future Model Integration)

1. **Multi-Person / Wheelchair Scene Pose (`YOLO-Pose` / `MediaPipe Pose`)**: Detect abrupt head/torso descent out of seated wheelchair bounding region over short temporal windows (`POSSIBLE_FALL`).
2. **Repetitive Jerking / Limb Oscillation Heuristics**: High-frequency torso/limb motion anomaly with sustained duration (`>= 4s`) -> `POSSIBLE_SEIZURE` candidate cue, gated by confidence (`>= 0.65`) and multi-frame confirmation to suppress false alarms during self-repositioning.
3. **Interactive Check-In (`NO_RESPONSE`)**: Triggered only when an active caregiver/companion prompt or fall cue receives zero gaze/switch/voice acknowledgement within a configurable window — never from passive resting stillness.
4. **Offline Replay Benchmark**: Evaluate sensitivity, false alerts per hour, and occlusion handling on recorded benchmark clips via `ReplayWatchBackend` before live room deployment.
