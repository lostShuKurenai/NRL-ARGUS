# P17 Fall Detection Validation & Limitations

**Timestamp:** `2026-12-08T16:30+05:30`

---

## 1. Experimental Heuristic Validation (`PoseHeuristicFallDetector`)

- **Confirmed in Replay (`scripts/run_watch_replay.py`):**
  - Rapid downward hip velocity + horizontal torso transition (`angle >= 50 deg` or `aspect >= 1.25`) sustained over `3` confirmation frames triggers `POSSIBLE_FALL` (`confidence=0.92`).
  - `wheelchair_transfer_active=True` resets confirmation streak (`suppressed_wheelchair_transfer`) to avoid false alarms during assisted bed/chair transfers.
- **Scenarios Explicitly Requiring Multi-User Recorded Benchmark Before Field Use:**
  - Bending forward to pick up dropped items, reaching sideways, caregiver leaning into frame (occlusion), rapid sitting down, and low oblique camera angles.
  - Because no recorded wheelchair-user fall ground-truth dataset is available locally, clinical sensitivity and false-alarms-per-hour remain **unmeasured**.
