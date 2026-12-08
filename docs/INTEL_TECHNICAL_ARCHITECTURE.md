# Intel technical architecture

| Path | Processing | Output |
| --- | --- | --- |
| Assist | Camera → MediaPipe face/iris → two normalized eye crops and 8D geometry → DS-CNN ONNX CPU → personalized screen calibration → filtered cursor, confidence and dwell | Confirmable patient request |
| Care | Local request store and SQLite → HTTP polling with connection status → authenticated caregiver review and acknowledgement | Request status, chime and read-only telemetry |
| Drive | Hand landmarks → 104D normalized geometry → Hand V2 CPU PyTorch MLP → temporal and confidence gates → explicit simulator arming | 2D simulated direction. Physical STOP. |
| Reach | Typed events and shared alert supervisor → acknowledgement, resolution and separate local E-STOP latch | Local safety status. MQTT, Watch and Companion are experimental. |

The gaze model is a 97,146-parameter depthwise separable CNN combining two eye streams and face geometry into yaw and pitch. The tensor contract is two `1×3×64×96` eye inputs and a `1×8` geometry input, with a `1×2` gaze result. The training corpus was MPIIFaceGaze with participant-separated evaluation. Historical held-out test mean angular error was **5.1002°**. The P14.1 report records **1.80 ms** Ryzen CPU inference with two threads and a single personalized 16-point session with **0.1170** normalized screen RMSE. Screen RMSE and angular model error describe different measurements.

Hand V2 has **22,151** parameters, seven classes and a **104D** feature contract. The preserved dataset comprised six sessions and 4,200 samples from participant `p001`. The held-out `s06` result was **91%** over 700 samples. Accuracy across participants is unmeasured. Open-palm recall was **93%** and closed-fist recall **86%** on that split. Confidence rejection, stale-input checks, tracking-loss STOP and a local keyboard E-STOP supplement prediction.

The launch profile favors the lightweight ONNX candidate and uses two CPU threads for gaze. A calibration profile is isolated by checkpoint hash, camera signature and screen geometry. The Pi 4B 4 GB runtime profile and ARM64 dependency manifest are available. Actual thermals, latency, USB camera behavior and ESP32 communication need bench verification. The running demo uses software-only motor output and sends no raw webcam frames to Care.

Evidence is in [P14.1 AI performance](../reports/P14_1_AI_PERFORMANCE_REPORT.md) and [Intel test results](../reports/INTEL_DEMO_TEST_RESULTS.md).
