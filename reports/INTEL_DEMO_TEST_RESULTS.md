# Intel demo test results

Environment was Arch Linux x86-64, Python 3.14.8, ONNX Runtime 1.32.0 and CPU PyTorch 2.15.0. The sandbox provided no webcam device and denied IPv4 TCP socket creation.

| Check | Observed result |
| --- | --- |
| `.venv/bin/python -m compileall -q src scripts tests main.py` | Passed |
| `.venv/bin/python -m unittest discover -s tests -v` | 175 ran in 80.901 seconds. 168 passed. Seven encountered `PermissionError: [Errno 1] Operation not permitted` during socket creation (six errors, one subprocess exit-code failure). |
| `tests.test_p15_reach_suite` | 4 passed. Typed event validation, persistent unresolved lock, explicit simulated E-STOP lifecycle, low-confidence gaze rejection, authenticated request acknowledgement, heartbeat recovery and blocked remote motor endpoints. |
| Existing camera and safety suites within discovery | Passed for disconnect, tracking loss, stale commands, E-STOP latch, disarmed reset, and dry-run STOP. |
| Launcher | Bash syntax passed. Startup from another directory, menu exit and an already-held lock checked. Options 4 and 5 executed successfully. |
| Headless app smoke | Assist with DS-CNN ONNX and no camera, Eye Lab diagnostic with DS-CNN ONNX, and camera-free Hand Simulator keyboard diagnostics all exited successfully. |
| Live-mode startup without a camera | Eye Lab camera-required mode and Hand V2 live mode exited with status 1 and clear diagnostics. Hand V2 loaded successfully and the dry-run motor shutdown reported STOP. |
| Model, schema and calibration smoke | Gaze registry 7/7, DS-CNN finite `1×2` output and Hand V2 finite `1×7` output on synthetic tensors. Original 1200×900 calibrated profile loaded by hash. |
| Dashboard JavaScript | Syntax parsed with Node. Browser audio and LAN reconnect require a phone check. |

The seven sandbox-blocked cases are the socket-based Integration, P11 analytics, P13.1 caregiver/reconnect, P6 SQLite/reconnect, P7 LAN/PWA, simulator/dashboard HTTP, and P7 synthetic HTTP CLI checks. These cases remain in discovery. The socket-free handler regression exercises request and authorization logic separately.

Webcam calibration, GUI operator interaction, smartphone LAN/audio, Raspberry Pi and ESP32 bench testing remain unverified in this takeover. Follow [the live guide](../docs/INTEL_LIVE_DEMO_GUIDE.md) for physical rehearsal.
