# P16 Temporal Safety Validation Report

**Timestamp:** `2026-12-08T16:18+05:30`
**Module:** `src/hand/motion_v4.py`, `src/hand/classifier.py`, `src/hand/reach_vocabulary.py`

---

## 1. Temporal Safety Filter Architecture

`ARGUSMotionV4Hybrid` enforces layered abstention and immediate STOP priority:
1. **Mode & Safety Lock Gate:** `mode_is_mobility=False` or `safety_locked=True` immediately returns `STOP` (`non_mobility_mode_stop` / `safety_locked_stop`).
2. **Stale Frame & Tracking Loss Gate:** Missing/invalid landmarks or `(now_s - frame_timestamp_s) > max_frame_age_s` (`0.40s` default) immediately resets streaks and returns `STOP`.
3. **Multi-Hand Ambiguity & OOD Gate:** `hand_count > 1` (`multi_hand_ambiguity_stop`) or degenerate/out-of-bounds palm span immediately returns `STOP`.
4. **Zero-Delay STOP / E-STOP Priority:** `OPEN_PALM` (`STOP`) and `CLOSED_FIST` (latched `EMERGENCY_STOP`) bypass all hysteresis and `hold_duration_s` delays.
5. **Configurable Hold Duration (`hold_duration_s=0.50s`):** Directional movement (`FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`) requires `move_hysteresis_frames`, confidence `>= min_v2_confidence`, margin `>= 0.14`, geometric agreement, explicit `armed=True`, and continuous hold `>= hold_duration_s` (`0.50s` starting target) within `move_auth_ttl_s`.

## 2. Automated Verification (`tests/test_p16_ai_and_safety.py`, `tests/test_p13_milestone5_v3_and_hand.py`, `tests/test_p11_platform_suite.py`)

- Verified non-mobility mode -> `STOP` (`non_mobility_mode_stop`).
- Verified `safety_locked=True` -> `STOP` (`safety_locked_stop`).
- Verified zero-delay `OPEN_PALM` -> `STOP` and `CLOSED_FIST` -> latched `STOP`.
- Verified stale frame, multi-hand ambiguity, OOD tiny palm, and hybrid disagreement -> `STOP`.
- Verified `ReachExperimentalTracker` `THREE_FINGERS_HOLD` `2.0s` unlock request cannot bypass `estop_latched` or `safety_locked`.
