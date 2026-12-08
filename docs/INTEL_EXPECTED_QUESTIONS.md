# Intel expected questions

**What runs locally?** Camera capture, landmarks, CPU inference, calibration, dwell and simulator safety run on the laptop. Care receives request and status data over the local network.

**Why ONNX for gaze and PyTorch for hands?** DS-CNN ONNX is the lightweight profiled gaze artifact. Hand V2 preserves the validated seven-class CPU PyTorch pipeline. Both are loaded and exercised in diagnostics.

**How accurate is it?** DS-CNN measured 5.1002° mean angular error on the participant-held-out gaze test. Hand V2 measured 91% on one participant's reserved 700-sample session. Screen targeting depends on individual calibration, camera position and lighting.

**What happens when tracking is lost?** Gaze selection pauses or cancels. Simulated mobility commands expire and the simulator stops. Fist E-STOP is latched and an explicit local reset returns to DISARMED.

**Can the phone control the chair?** Care shows telemetry and handles requests and alerts. It has no motor control path. Physical output stays STOP.

**Will it run on the Pi?** There is an ARM64 runtime package and a deployment configuration for the Pi 4B. The current results are from x86 software checks and earlier laptop measurements. The Pi/ESP32 bench is a separate validation step.

**What happens on a network interruption?** Care displays reconnecting and backs off polling. Requests in the integrated application remain local in SQLite. Reconnection and audio require phone rehearsal on the chosen LAN.

**Does Watch diagnose falls or other events?** Watch is experimental. The Reach walkthrough generates a labelled synthetic cue to demonstrate an alert state transition. The platform makes no medical diagnosis.
