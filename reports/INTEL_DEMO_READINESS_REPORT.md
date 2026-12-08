# Intel demo readiness

**Status** — Launcher and headless rehearsal assets are ready. Live sign-off depends on an operator webcam calibration and phone rehearsal on the selected LAN.

| Component | Demo gate |
| --- | --- |
| Assist | Headless startup and shutdown, Focus4/Horizontal2 logic, selection and confirmation, and explicit manual fallback verified. Calibrate and rehearse gaze with the intended operator. |
| Care | Socket-free handler verifies authentication, request acknowledgement, heartbeat recovery and motor blocking. Rehearse real LAN login, sound, disconnect/reconnect and optional urgent Help flow. |
| Drive | Hand V2 inference contract and automated simulator safety verified. Rehearse the live hand gestures and STOP transitions with no physical motors connected. |
| Eye Lab | DS-CNN ONNX diagnostic entry point runs headless. Rehearse landmarks, irises and cursor views with a camera. |
| Reach | Launcher option 5 uses a deterministic SIMULATED cue and a separate E-STOP latch. Full P15 experimental services stay outside the live flow. |
| Fallback | Camera-free local Assist uses manual mouse input and an in-memory request store. Rehearse it on the presentation display. |

Use [the live guide](../docs/INTEL_LIVE_DEMO_GUIDE.md) for five- and ten-minute scripts and the manual checklist. [Technical architecture](../docs/INTEL_TECHNICAL_ARCHITECTURE.md) and [expected questions](../docs/INTEL_EXPECTED_QUESTIONS.md) cover metrics, deployment and limitations.
