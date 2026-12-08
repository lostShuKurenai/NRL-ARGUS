# P17 Motion Analysis Limitations

**Timestamp:** `2026-12-08T16:30+05:30`

---

## 1. Non-Diagnostic Boundary

- `RepetitiveMotionAnalyzer` (`src/reach/watch.py`) measures temporal displacement amplitude and sign-reversal oscillation counts (`POSSIBLE_SEIZURE` experimental cue).
- **It is NOT a medical seizure detector.** Clinical epilepsy/seizure detection requires IRB-approved video-EEG datasets, clinical validation, and regulatory clearance.
- **False-Positive Risks:** Repetitive hand waving, wheelchair vibration over rough tiles, fan/curtain background motion, or caregiver physical therapy can resemble periodic oscillation.
- **False-Negative Risks:** Tonic (rigid/non-convulsive) or absence seizures exhibit little limb oscillation; camera occlusion or darkness prevents visual observation.
- **No-Response Safeguard:** `NoResponseMonitor` never infers unconsciousness from stillness alone; it only reports `NO_RESPONSE` when a caregiver-initiated check-in window expires while camera & tracking remain valid.
