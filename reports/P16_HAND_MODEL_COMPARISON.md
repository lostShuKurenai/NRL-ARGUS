# P16 Hand Model Comparison Report

**Timestamp:** `2026-12-08T16:18+05:30`
**Tool:** `scripts/run_p16_benchmarks.py`

---

## 1. Preserved Default vs Experimental Backends (`p001` Session-Disjoint Evaluation)

| Model | Session | Accuracy | Macro F1 | Open Palm Recall | Closed Fist (E-STOP) Recall | Other Hand Recall | CPU Latency | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Hand V2 (`104D` MLP)** | `s05` (val) | `85.71%` | `0.8536` | `66.0%` | `68.0%` | `70.0%` | `0.0725 ms` | **Active Default** |
| **Hand V2 (`104D` MLP)** | `s06` (test) | **`91.00%`** | **`0.9101`** | **`93.0%`** | `86.0%` | **`73.0%`** | `0.0725 ms` | **Active Default** |
| Geometric Directional | `s05` (val) | `84.29%` | `0.8303` | `97.0%` | `94.0%` | `29.0%` | `< 0.1 ms` | Used as Motion V4 safety check |
| Geometric Directional | `s06` (test) | `83.29%` | `0.8232` | `99.0%` | `90.0%` | `26.0%` | `< 0.1 ms` | High `other_hand` false-positive risk alone |
| Hand V3 Exp (`104D` MLP) | `s05` (val) | `88.00%` | `0.8765` | `76.0%` | `82.0%` | `64.0%` | `~0.08 ms` | Experimental (`s06` untouched) |
| `TinyHandTemporalTCN` (8-frame) | Synthetic | N/A | N/A | N/A | N/A | N/A | `0.1787 ms` | Architecture benchmark only (untrained) |

## 2. Experimental ARGUS Reach Vocabulary (`src/hand/reach_vocabulary.py`)

- Defined in `configs/gesture_vocabulary_p16_reach.json` strictly separate from Hand V2 (`configs/gesture_vocabulary.json`):
  - `INDEX_UP` -> `FORWARD` (sim-only)
  - `V_SIGN` -> `BACKWARD` (sim-only)
  - `THUMB_LEFT` -> `LEFT` (sim-only)
  - `THUMB_RIGHT` -> `RIGHT` (sim-only)
  - `OPEN_PALM` -> `STOP` (normal stop)
  - `CLOSED_FIST` -> `STOP` (latched emergency stop)
  - `THREE_FINGERS_HOLD` (`>= 2.0s`) -> simulated unlock **request** (`WheelchairCommand.STOP`, blocked if `estop_latched` or `safety_locked`)
- Preserves Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`) as the active production demonstration backend until multi-participant P16 data is collected and validated.
