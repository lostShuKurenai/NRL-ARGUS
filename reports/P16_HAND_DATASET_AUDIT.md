# P16 Hand Dataset Audit Report

**Timestamp:** `2026-12-08T16:18+05:30`
**Dataset Root:** `data/raw/hand_landmarks` (audited via `scripts/inspect_hand_dataset.py` and `scripts/run_p16_benchmarks.py`)

---

## 1. Dataset Inventory & Quality Metrics

- **Participants:** `1` (`p001` only — cross-participant generalization is NOT established)
- **Sessions:** `6` (`20261206_s01` through `20261206_s06`)
- **Total Recorded Lines / Valid Samples:** `4,200` / `4,200` (`0` invalid/rejected)
- **Exact Duplicates Dropped / Near Duplicates:** `0` / `0`
- **Gesture Vocabulary (`v2_7class`):** Balanced `600` samples per class (`100` per class per session):
  - `open_palm`: `600`
  - `closed_fist`: `600`
  - `point_up`: `600`
  - `point_left`: `600`
  - `point_right`: `600`
  - `point_down`: `600`
  - `other_hand`: `600`
- **Handedness Distribution:** `Right: 2,116` (`50.38%`), `Left: 2,084` (`49.62%`)

## 2. Per-Session Distribution & Leakage Controls

| Session | Valid Samples | Right | Left | Missing Classes | Role |
| --- | ---: | ---: | ---: | --- | --- |
| `p001/20261206_s01` | `700` | `307` | `393` | None | Train |
| `p001/20261206_s02` | `700` | `362` | `338` | None | Train |
| `p001/20261206_s03` | `700` | `360` | `340` | None | Train |
| `p001/20261206_s04` | `700` | `387` | `313` | None | Train |
| `p001/20261206_s05` | `700` | `351` | `349` | None | Dev Validation |
| `p001/20261206_s06` | `700` | `349` | `351` | None | Held-Out Test |

- **Session Leakage Guard:** Standardizer fit strictly on `s01..s04`; `s06` remains untouched held-out evaluation.
- **Privacy:** Numerical 21×3 landmarks + metadata only; zero raw webcam images saved by default.
- **Collector Upgrade (`scripts/collect_hand_dataset.py`):** Added `--vocabulary-version` (`v2_7class` | `p16_reach_exp`), `--camera-meta`, and automatic `dataset_manifest.json` generation while preserving pause, discard, duplicate-hash rejection, and strict `STOP` guard.

## 3. Remaining Data Collection Gaps

- Multi-participant data (`p002..p010+`) across diverse hand sizes, lighting, backgrounds, and distances (`docs/P16_MULTI_USER_DATA_COLLECTION_GUIDE.md`) is required before cross-user accuracy claims.
- Dedicated landmark samples for the experimental `p16_reach_exp` vocabulary (`INDEX_UP`, `V_SIGN`, `THUMB_LEFT`, `THUMB_RIGHT`, `THREE_FINGERS_HOLD`) have NOT yet been collected; existing Hand V2 data was NOT relabeled.
