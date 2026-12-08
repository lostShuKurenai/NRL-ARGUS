# ARGUS Reach Performance Report

**Timestamp:** `2026-12-08T17:10+05:30`
**Hardware:** AMD Ryzen 5 5500U (`6c/12t`), `7,248.5 MB` RAM (Laptop x86_64 CPU)

---

## 1. Measured Model Inference Latency & Footprint

| Component | Configuration | Mean Latency | Memory / Size |
| --- | --- | ---: | ---: |
| **DS-CNN Gaze ONNX** (`argus_gazenet_best.onnx`) | `1` / **`2`** / `4` threads (`CPUExecutionProvider`) | `1.720` / **`1.569`** / `1.259 ms` | `420,446 B` |
| **MobileNetV3 Gaze ONNX** (`argus_gazenet_best.onnx`) | `1` / `2` / `4` threads (`CPUExecutionProvider`) | `2.773` / `2.453` / `2.471 ms` | `4,251,248 B` |
| **Hand V2 `104D` MLP** (`hand_mlp_v2_selected.pt`) | `1` / **`2`** / `4` threads (PyTorch CPU) | `0.1042` / **`0.0986`** / `0.0976 ms` | `95,721 B` |
| **TinyHandTemporalTCN** (untrained 8-frame prototype) | `2` threads | `0.1787 ms` | Lightweight 1D CNN |
| **Edge Benchmark Peak RSS** (`run_p19_edge_benchmark.py`) | Dual ONNX + Hand V2 loaded | — | `328.79 MB` |

## 2. Subsystem & Stress Benchmarks

- **Watch Replay (`scripts/run_watch_replay.py`):** `4` replay observations dispatched in `0.672 ms`; total runtime `40.8 ms`; peak RSS `79.67 MB`.
- **Bounded 500-Step Stress (`scripts/run_p20_platform.py stress --iterations 500`):** `0.049s` wall time (`25.0s` simulated time), `0` unintended movements, RSS `267.94 MB -> 268.07 MB` (`+0.12 MB`).
- **System Health Snapshot (`scripts/run_p20_platform.py health`):** CPU `4.9%`, RAM `68.2%` (`4943.1 / 7248.5 MB`), `7/7` gaze registry models ready.

*Note: All timings above are x86_64 laptop CPU measurements. Live webcam end-to-end FPS on physical Raspberry Pi 4B (`aarch64`) remains unmeasured until Pi hardware access.*
