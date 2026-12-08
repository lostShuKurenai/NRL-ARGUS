# NRL_ARGUS — Genuine Human Hand Landmark Dataset Specification (P2.2)

- **Project:** NRL_ARGUS
- **Phase:** P2.2 (Design Only — Do NOT collect data or train models yet)
- **Constraint:** Genuine human MediaPipe landmarks only (zero synthetic sine/geometric samples; no unrelated external dataset downloads).

---

## 1. Directory Structure

```text
data/
├── raw/
│   └── hand_landmarks/
│       └── <participant_id>/                  # Anonymous ID, e.g., p001
│           └── <session_id>/                  # e.g., 20261206_s01
│               ├── session_meta.json          # Camera, lighting, mirror, operator notes
│               └── samples.jsonl              # Append-safe 1-JSON-object-per-sample stream
└── processed/
    └── hand_features/
        ├── manifest.json                      # Session/participant split map & SHA-256 checksums
        └── dataset_v1_wrist_l2_63d.npz        # Split arrays (X_train, y_train, X_val, y_val, X_test, y_test)
```

---

## 2. File Formats & Per-Sample Schema

- **Raw Format (`samples.jsonl`):** Line-delimited JSON so unexpected interruption during webcam recording never corrupts prior samples.
- **Session Metadata (`session_meta.json`):** `participant_id`, `session_id`, `started_utc`, `camera_index`, `resolution` (`[640, 480]`), `camera_mirrored` (`false`), `lighting_condition` (`bright_indoor`, `normal_indoor`, `dim_indoor`), `background_type`, `notes`.
- **Per-Sample Record (`samples.jsonl` line):**

| Field | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `string` | Unique `<session_id>_<seq:06d>` identifier |
| `gesture_label` | `string` | One of the 7 trainable labels (`open_palm`, `closed_fist`, `point_up`, `point_left`, `point_right`, `point_down`, `other_hand`) |
| `feature_schema_version` | `string` | `"v1_wrist_l2_63d"` (and `"v2_isotropic_geom_86d"` when added) |
| `raw_landmarks` | `float[21][3]` | Exact `(x, y, z)` coordinates returned by `MediaPipeHandLandmarker` |
| `normalized_features` | `float[63]` | Output of `normalize_hand_landmarks(raw_landmarks)` |
| `participant_id` | `string` | Anonymous ID (`p001`, `p002`, ...) — no PII |
| `session_id` | `string` | Unique recording session ID |
| `timestamp_utc` | `string` | ISO-8601 UTC capture timestamp |
| `timestamp_ms` | `int` | Monotonic MediaPipe video timestamp (ms) |
| `handedness` | `string` | `"Left"` or `"Right"` reported by MediaPipe (or `"Unknown"`) |
| `handedness_score` | `float` | Handedness confidence (stored as metadata only, never gesture confidence) |
| `camera_mirrored` | `bool` | Locked to `false` (unmirrored raw BGR frames) |
| `lighting_condition` | `string` | Session lighting tag (`bright_indoor`, `normal_indoor`, `dim_indoor`) |
| `distance_band` | `string` | Expected operator distance (`near` ~30cm, `medium` ~55cm, `far` ~85cm) |
| `valid` | `bool` | Must pass `extract_landmark_array`, `is_valid_normalized_feature`, and non-duplicate checks |
| `landmark_sha256` | `string` | SHA-256 of rounded `raw_landmarks` (`round(val, 4)`) for duplicate detection |

---

## 3. Invalid & Duplicate Sample Handling

- **Invalid Sample Rejection (Never Saved as Training Sample):**
  - `hand_detected == False` (`NO_HAND` is handled programmatically, never stored as a zero vector).
  - `landmarks.shape != (21, 3)` or any `NaN`/`Inf` coordinate.
  - Zero-scale or degenerate landmarks (`max_distance <= 1e-6` or `is_valid_normalized_feature == False`).
  - `camera_mirrored != false` mismatch with session config.
- **Duplicate & Near-Duplicate Prevention:**
  - **Capture Stride:** Record at most 1 sample every `200 ms` (`~5 Hz`) during collection so adjacent 30 FPS frames are not near-identical clones.
  - **Hash Deduplication:** Compute `landmark_sha256` over rounded `raw_landmarks`; drop consecutive or session-internal exact hash matches (e.g., frozen camera frames).
  - **Motion/Pose Diversity Check:** Reject bursts where L2 distance between consecutive normalized 63D vectors is `< 1e-3` unless intentionally capturing static hold variation across a longer interval.

---

## 4. Data Leakage Prevention & Split Strategy

- **Rule 1 (No Random Frame Splitting):** Never split individual frames randomly across train/val/test; consecutive frames from the same continuous clip are highly correlated and cause severe optimistic leakage.
- **Rule 2 (Session & Participant Grouping):**
  - **Multiple participants (`>= 3`):** Group splits strictly by `participant_id` (`GroupShuffleSplit` / `StratifiedGroupKFold` by participant).
  - **Single/few participants (`1–2`):** Group splits strictly by `session_id` captured on separate times/lighting/camera placements (`~70%` train sessions, `~15%` validation sessions, `~15%` held-out test sessions).
- **Rule 3 (Class Balance):** Every split (`train`, `val`, `test`) must contain samples from all trainable classes and both left/right hands.

---

## 5. Practical Genuine Sample Collection Plan

- **Trainable Classes (7):** `open_palm`, `closed_fist`, `point_up`, `point_left`, `point_right`, `point_down`, `other_hand`.
- **Target per Session:** `~100` stride-sampled (`5 Hz`, `~20 s` active holding with slight natural distance/tilt variation) genuine samples per class per session (`~700` samples/session, split across Left & Right hands: e.g., `50` Right + `50` Left).
- **Minimum Sessions for Initial Baseline (P3):** `6` independent sessions (`4` Train, `1` Validation, `1` Test) across varied indoor lighting (`normal`, `bright`, `dim`) and distances (`near`, `medium`, `far`).
- **Resulting Dataset Target:**
  - `~600` genuine samples per class (`~400` train, `~100` val, `~100` test).
  - `~4,200` total samples across 7 classes (or `~3,600` if `other_hand` is excluded after user decision).
  - Stretch target before hardware trials: `1,000+` samples/class across multiple participants (`>= 3` participants).

### Practical Collection Workflow (Future P3)
1. Verify lighting, camera angle, and `camera_mirrored=false` in `session_meta.json`.
2. Operator sits in realistic wheelchair posture (`30–85 cm` from camera); dry-run `STOP` locked throughout.
3. Guided collector prompts one class at a time with `2–3 s` prep countdown (eliminating P2.1 transition lag frames from being mislabeled!), capturing at `~5 Hz` for `10 s` Right hand + `10 s` Left hand while varying slight wrist tilt and distance.
4. For `other_hand`, record natural resting hands, waving, adjusting glasses, and mid-transition poses.
5. Run automated validation & session-grouped split builder (`manifest.json`), verifying zero NaNs, zero duplicates, and zero cross-session leakage before any model training.
