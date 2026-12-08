# P21 Complete Regression Validation Report

**Execution Timestamp:** `2026-12-08`  
**Environment:** Arch Linux (`x86_64`), Python `3.14.8` (`.venv`), CPU PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0`, OpenCV `4.14.0`, MediaPipe `1.3.0`

---

## 1. Automated Verification Results (Observed After Final Code Edit)

| Check Command | Observed Result | Scope & Details |
| :--- | :--- | :--- |
| `.venv/bin/python -m compileall -q src scripts tests main.py` | **Passed** | Zero syntax or bytecode compilation errors |
| `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh` | **Passed** | Valid Bash syntax on both master and Intel demo launchers |
| `.venv/bin/python -m unittest discover -s tests -v` | **`206 / 206` Passed (`123.976s`)** | `0` failures, `0` errors, `0` skipped (`198` preserved P0–P20 tests + `8` new P21 integration tests in `tests/test_p21_integration_and_readiness.py`) |
| `node --check` on Care V3 `DASHBOARD_HTML` `<script>` | **Passed** | Zero JavaScript syntax errors |
| `scripts/run_argus_launcher.py --dry-run` | **Passed** | `9/9` module cards verified, `7/7` gaze registry models, Hand V2 + DS-CNN ONNX SHA-256 intact, `/dev/video0` & `/dev/video1` detected |
| `scripts/run_realtime_endurance_test.py --mode 60s` | **`PASSED` (`60.121s`)** | `600` steps @ `10 Hz`, `0` errors, `0` unexpected movements, `physical_motor_output: STOP`, RSS `271.21 -> 273.42 MB` |

---

## 2. New P21 Targeted Regression Tests (`tests/test_p21_integration_and_readiness.py`)

1. `test_all_nine_reach_profiles_load_and_preserve_safety_invariants` — verifies all 9 profiles load from `configs/argus_reach_profiles.json`, `physical_motors_enabled=False`, `pi4_distributed_room_watch.can_arm_mobility=False`.
2. `test_paginated9_reachable_via_cycle_layout_mode_and_contains_all_9_requests` — verifies `paginated9` is reachable in live layout cycling, exposes all 9 canonical requests across Pages 1–3 with `Next Page` + `Rest Eyes`, and avoids top nav tab overlap.
3. `test_rest_eyes_resume_via_caregiver_http_and_local_store` — verifies gaze resume stays rejected while Care Dashboard `POST /api/patient/resume_rest` cleanly resumes both in-process and remote HTTP controllers.
4. `test_recorded_motion_watch_backend_and_video_evaluation_pipeline` — evaluates a real synthetic `.avi` video clip with ground-truth annotations, posts events to `POST /api/watch`, locks `SafetyEventSupervisor`, and preserves `None` metrics when unannotated.
5. `test_ui_usability_nav_bar_tracking_loss_reply_and_rest_eyes` — verifies `1200x900` & `800x480` renders across `TRACKING_LOST`, `CAREGIVER REPLY`, and `Rest Eyes` overlays.
6. `test_graphical_launcher_readiness_and_webcam_conflict_guard` — verifies readiness checks & exclusive single-webcam enforcement in `LauncherProcessManager`.
7. `test_realtime_endurance_bounded_smoke_and_watch_security` — verifies monotonic real-time endurance loop (`4.5s` @ `20 Hz`, SQLite restart recovery) plus `401` LAN auth & `400` nested forbidden key rejection on `POST /api/watch`.
8. `test_run_argus_reach_profile_mqtt_companion_and_cli_parsing` — verifies `--reach-profile`, `--mqtt`, `--companion`, and `run_companion.py --auth-token` runtime initialization end-to-end (`physical_motor_command: STOP`).
