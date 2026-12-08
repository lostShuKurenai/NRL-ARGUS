# P19 Edge Optimization Report

**Timestamp:** `2026-12-08T16:55+05:30`
**Measurement Tool:** `scripts/run_p19_edge_benchmark.py`

---

## 1. Laptop x86_64 CPU Thread Sweep (`Ryzen 5 5500U`)

*Important: Measurements below were captured on the x86_64 development laptop (`CPUExecutionProvider`, PyTorch `2.15.0+cpu`, ORT `1.32.0`). Actual Raspberry Pi 4B (`aarch64` Cortex-A72) timings require execution on physical Pi hardware.*

| CPU Threads | DS-CNN ONNX FP32 (`argus_gazenet_best.onnx`) | MobileNetV3 ONNX FP32 | Hand V2 `104D` MLP |
| ---: | ---: | ---: | ---: |
| `1` thread | `1.720 ms` | `2.773 ms` | `0.1042 ms` |
| **`2` threads (Pi Default)** | **`1.569 ms`** | `2.453 ms` | `0.0986 ms` |
| `4` threads | `1.259 ms` | `2.471 ms` | `0.0976 ms` |

- **Peak Process RSS:** `328.79 MB` (well within `2,400 MB` Pi target).
- **Mode Separation & Buffers:** `LatestFrameSlot` drops stale camera backlog; `COMMUNICATION` prioritizes eye/gaze inference while `MOBILITY_SIM` prioritizes hand inference (`configs/pi4_deployment.json` sets `threads=2`, `640x480` `MJPG`, `buffer_size=1`, `hand_infer_hz=12`, `eye_infer_hz=12`, `ui_render_hz=15`).
- **Quantization Policy:** FP32 DS-CNN ONNX (`420 KB`) remains the promoted baseline; INT8 quantization is NOT promoted without live parity & accuracy validation.
