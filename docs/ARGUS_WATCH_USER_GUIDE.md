# ARGUS Watch — Experimental Safety Monitoring User Guide

## Overview
**ARGUS Watch** (`src/reach/watch.py`) is an experimental assistive safety monitoring subsystem that produces conservative cues (`POSSIBLE_FALL`, `POSSIBLE_SEIZURE`, `NO_RESPONSE`, `CAMERA_BLOCKED`, `CAMERA_OFFLINE`) and routes urgent cues into `SafetyEventSupervisor` and **ARGUS Care** (`GET /api/watch`).

## Running the Watch Replay Validation
```bash
.venv/bin/python scripts/run_watch_replay.py
```

## Camera Sources & Origin Labels
- Every Watch observation includes an explicit origin label: `LIVE`, `RECORDED`, or `SIMULATED`.
- Recorded video (`RecordedVideoWatchSource`) and synthetic tests (`SimulatedWatchSource`, `ReplayWatchBackend`) are never presented as live patient events.
- Caregiver mobile browsers receive event metadata only (`raw_video_streamed: false`); diagnostic video previews remain local (`render_watch_diagnostic_frame`).

## Camera Health & Mobility Safety
- Obstructed lenses, excessive darkness, frozen frames, and offline cameras trigger `CAMERA_BLOCKED` / `CAMERA_OFFLINE` notifications instead of false medical alerts.
- Urgent Watch alerts lock simulated mobility (`DISARMED`, arming blocked) until explicitly resolved by a caregiver, and resolving an alert leaves the wheelchair disarmed.
