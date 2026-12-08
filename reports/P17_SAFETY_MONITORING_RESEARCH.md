# P17 Safety Monitoring Research Report (ARGUS Watch)

**Timestamp:** `2026-12-08T16:30+05:30`
**Scope:** `src/reach/watch.py`, `src/reach/supervisor.py`, `scripts/run_watch_replay.py`

---

## 1. Architecture Summary

- **Multi-Source Interface (`WatchFrameSource`, `WatchSourceType`):** Supports `room_camera`, `usb_webcam`, `recorded_video`, `rtsp_camera`, `companion_camera`, and `simulated_stream`, tagging every `WatchObservation` with explicit `origin` (`LIVE`, `RECORDED`, or `SIMULATED`) so replay/synthetic cues are never presented as live events.
- **Camera Health Isolation (`CameraHealthMonitor`):** Detects `CAMERA_OFFLINE` (empty feed or timeout), `CAMERA_BLOCKED` (dark/covered lens, uniform frame, excessive darkness `mean < 18.0`, frozen identical frames via BLAKE2b hash across `>= 8` frames), and `DEGRADED_LATENCY` (`> 250 ms`), plus bounded exponential reconnect backoff (`0.5s, 1.0s, 2.0s, 5.0s`). Camera failures never emit medical alerts or lock mobility as falls.
- **Experimental Detectors:**
  - `PoseHeuristicFallDetector`: separates pose angle/aspect + downward hip velocity from temporal confirmation (`confirm_frames=3`) and suppresses alerts during flagged `wheelchair_transfer_active`.
  - `RepetitiveMotionAnalyzer`: non-diagnostic limb oscillation frequency/amplitude heuristic (`window_size=16`, `min_cycles=4`) gated by tracking confidence.
  - `NoResponseMonitor`: caregiver-initiated response check-in window (`response_window_s`), returning `UNKNOWN` if camera/tracking is unavailable and `NO_RESPONSE` only when an active check window expires unobserved.

## 2. Measured Replay Benchmark (`scripts/run_watch_replay.py`)

- Replay alert dispatch latency (`4` steps): `0.672 ms`; total script runtime: `40.8 ms`; peak RSS: `79.67 MB`.
- Stillness/inactivity (`patient_inactivity_only=True`): suppressed (`WatchCueLabel.NONE`).
- Caregiver Watch View (`GET /api/watch` & Care V3 panel): event-only (`raw_video_streamed: false`); opt-in local diagnostic renderer (`render_watch_diagnostic_frame`) remains local.
