"""Genuine hand landmark dataset validation, deduplication, and grouped split export."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.hand.features import (
    extract_landmark_array,
    is_valid_normalized_feature,
    normalize_hand_landmarks,
)
from src.hand.geometry_features import (
    FEATURE_DIMS_BY_SCHEMA,
    SCHEMA_V1_63D,
    SCHEMA_V2_GEOM_84D,
    SCHEMA_V2_GEOM_HANDEDNESS_86D,
    SCHEMA_V3_FLEX_GEOM_104D,
    extract_feature_vector,
)

TRAINABLE_GESTURE_CLASSES: Tuple[str, ...] = (
    "open_palm",
    "closed_fist",
    "point_up",
    "point_left",
    "point_right",
    "point_down",
    "other_hand",
)
CLASS_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(TRAINABLE_GESTURE_CLASSES)}
INDEX_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(TRAINABLE_GESTURE_CLASSES)}

DEFAULT_RAW_DATA_DIR = Path("data/raw/hand_landmarks")
DEFAULT_PROCESSED_DATA_DIR = Path("data/processed/hand_features")
DEFAULT_V2_PROCESSED_DATA_DIR = Path("data/processed/hand_features_v2")


def compute_landmark_hash(raw_landmarks: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hash of rounded 21x3 landmarks."""
    rounded = np.round(np.asarray(raw_landmarks, dtype=np.float32), 4)
    return hashlib.sha256(rounded.tobytes()).hexdigest()


@dataclass(frozen=True)
class HandSampleRecord:
    """Validated raw hand landmark record stored in samples.jsonl."""

    sample_id: str
    gesture_label: str
    raw_landmarks: np.ndarray
    normalized_features: np.ndarray
    feature_schema_version: str
    participant_id: str
    session_id: str
    timestamp_utc: str
    timestamp_ms: int
    handedness: str
    handedness_score: Optional[float]
    image_width: int
    image_height: int
    camera_mirrored: bool
    lighting_condition: str
    distance_band: str
    landmark_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "gesture_label": self.gesture_label,
            "feature_schema_version": self.feature_schema_version,
            "raw_landmarks": np.asarray(self.raw_landmarks, dtype=float).tolist(),
            "normalized_features": np.asarray(self.normalized_features, dtype=float).tolist(),
            "participant_id": self.participant_id,
            "session_id": self.session_id,
            "timestamp_utc": self.timestamp_utc,
            "timestamp_ms": int(self.timestamp_ms),
            "handedness": self.handedness,
            "handedness_score": self.handedness_score,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "camera_mirrored": bool(self.camera_mirrored),
            "lighting_condition": self.lighting_condition,
            "distance_band": self.distance_band,
            "valid": True,
            "landmark_sha256": self.landmark_sha256,
        }


def validate_and_parse_record(raw: Dict[str, Any]) -> Tuple[Optional[HandSampleRecord], Optional[str]]:
    """Validate one JSONL sample dict and return HandSampleRecord or rejection reason."""
    try:
        label = str(raw.get("gesture_label", "")).strip().lower()
        if label not in CLASS_TO_INDEX:
            return None, f"invalid_label:{label}"

        if raw.get("valid") is False:
            return None, "marked_invalid"

        if bool(raw.get("camera_mirrored", True)):
            return None, "camera_mirrored_must_be_false"

        img_w = int(raw.get("image_width", 0))
        img_h = int(raw.get("image_height", 0))
        if img_w <= 0 or img_h <= 0:
            return None, "invalid_image_dimensions"

        coords = extract_landmark_array(raw.get("raw_landmarks"))
        baseline_63 = normalize_hand_landmarks(coords)
        if not is_valid_normalized_feature(baseline_63):
            return None, "invalid_baseline_features"

        stored_norm = raw.get("normalized_features")
        if stored_norm is not None:
            stored_arr = np.asarray(stored_norm, dtype=np.float32)
            if not is_valid_normalized_feature(stored_arr):
                return None, "invalid_stored_features"

        participant_id = str(raw.get("participant_id", "")).strip()
        session_id = str(raw.get("session_id", "")).strip()
        if not participant_id or not session_id:
            return None, "missing_participant_or_session_id"

        handedness = str(raw.get("handedness", "Unknown"))
        if handedness not in ("Left", "Right", "Unknown"):
            handedness = "Unknown"

        lm_hash = str(raw.get("landmark_sha256") or compute_landmark_hash(coords))
        record = HandSampleRecord(
            sample_id=str(raw.get("sample_id", "")),
            gesture_label=label,
            raw_landmarks=coords,
            normalized_features=baseline_63,
            feature_schema_version=str(raw.get("feature_schema_version", SCHEMA_V1_63D)),
            participant_id=participant_id,
            session_id=session_id,
            timestamp_utc=str(raw.get("timestamp_utc", "")),
            timestamp_ms=int(raw.get("timestamp_ms", 0)),
            handedness=handedness,
            handedness_score=(
                float(raw["handedness_score"]) if raw.get("handedness_score") is not None else None
            ),
            image_width=img_w,
            image_height=img_h,
            camera_mirrored=False,
            lighting_condition=str(raw.get("lighting_condition", "unknown")),
            distance_band=str(raw.get("distance_band", "unknown")),
            landmark_sha256=lm_hash,
        )
        return record, None
    except Exception as exc:
        return None, f"parse_error:{exc}"


def load_raw_sessions(
    raw_root: Path = DEFAULT_RAW_DATA_DIR,
    *,
    near_dup_l2_threshold: float = 1e-3,
) -> Tuple[List[HandSampleRecord], Dict[str, Any]]:
    """Load and validate all JSONL sessions under raw_root with duplicate diagnostics."""
    records: List[HandSampleRecord] = []
    rejected_reasons: Counter = Counter()
    seen_hashes: set[str] = set()
    exact_duplicates = 0
    near_duplicates = 0
    prev_by_session_label: Dict[Tuple[str, str], np.ndarray] = {}
    session_files = sorted(Path(raw_root).glob("*/*/samples.jsonl")) if Path(raw_root).exists() else []

    for jsonl_path in session_files:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_obj = json.loads(line)
            except json.JSONDecodeError:
                rejected_reasons["json_decode_error"] += 1
                continue

            rec, err = validate_and_parse_record(raw_obj)
            if rec is None:
                rejected_reasons[err or "unknown_rejection"] += 1
                continue

            if rec.landmark_sha256 in seen_hashes:
                exact_duplicates += 1
                rejected_reasons["exact_duplicate_hash"] += 1
                continue
            seen_hashes.add(rec.landmark_sha256)

            key = (rec.session_id, rec.gesture_label)
            prev_feat = prev_by_session_label.get(key)
            if prev_feat is not None:
                diff = float(np.linalg.norm(rec.normalized_features - prev_feat))
                if diff < near_dup_l2_threshold:
                    near_duplicates += 1
            prev_by_session_label[key] = rec.normalized_features
            records.append(rec)

    diagnostics = {
        "session_files_scanned": len(session_files),
        "accepted_samples": len(records),
        "rejected_samples": int(sum(rejected_reasons.values())),
        "rejection_reasons": dict(rejected_reasons),
        "exact_duplicates_dropped": exact_duplicates,
        "near_duplicates_flagged": near_duplicates,
        "class_distribution": dict(Counter(r.gesture_label for r in records)),
        "handedness_distribution": dict(Counter(r.handedness for r in records)),
        "participant_count": len({r.participant_id for r in records}),
        "session_count": len({r.session_id for r in records}),
    }
    return records, diagnostics


def assign_grouped_splits(
    records: Sequence[HandSampleRecord],
    *,
    seed: int = 42,
) -> Dict[str, List[HandSampleRecord]]:
    """Assign records to train/val/test without adjacent-frame leakage.

    Groups by `participant_id` when >= 3 participants exist; otherwise groups
    strictly by `session_id` (4/1/1 for 6 sessions, or ~70/15/15).
    """
    if not records:
        raise ValueError("Cannot split an empty dataset")

    participants = sorted({r.participant_id for r in records})
    sessions = sorted({r.session_id for r in records})
    rng = random.Random(seed)

    if len(participants) >= 3:
        group_attr = "participant_id"
        groups = list(participants)
    else:
        group_attr = "session_id"
        groups = list(sessions)

    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct {group_attr} groups for train/val/test split, "
            f"found {len(groups)}: {groups}"
        )

    rng.shuffle(groups)
    n = len(groups)
    if n == 6:
        n_train, n_val = 4, 1
    else:
        n_val = max(1, round(n * 0.15))
        n_test = max(1, round(n * 0.15))
        n_train = max(1, n - n_val - n_test)
        if n_train + n_val + n_test > n:
            n_train = n - 2
            n_val = 1

    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train : n_train + n_val])
    test_groups = set(groups[n_train + n_val :])

    splits: Dict[str, List[HandSampleRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        gid = getattr(rec, group_attr)
        if gid in train_groups:
            splits["train"].append(rec)
        elif gid in val_groups:
            splits["val"].append(rec)
        elif gid in test_groups:
            splits["test"].append(rec)
    return splits


def assign_explicit_session_splits(
    records: Sequence[HandSampleRecord],
    *,
    train_sessions: Sequence[str],
    val_sessions: Sequence[str],
    test_sessions: Sequence[str],
) -> Dict[str, List[HandSampleRecord]]:
    """Assign records using explicit disjoint session sets (e.g. reserving fresh test session)."""
    if not records:
        raise ValueError("Cannot split an empty dataset")
    t_set, v_set, te_set = set(train_sessions), set(val_sessions), set(test_sessions)
    if (t_set & v_set) or (t_set & te_set) or (v_set & te_set):
        raise ValueError("Train, validation, and test session sets must be strictly disjoint")
    splits: Dict[str, List[HandSampleRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        if rec.session_id in t_set:
            splits["train"].append(rec)
        elif rec.session_id in v_set:
            splits["val"].append(rec)
        elif rec.session_id in te_set:
            splits["test"].append(rec)
    return splits


def export_prepared_dataset(
    raw_root: Path = DEFAULT_RAW_DATA_DIR,
    output_dir: Path = DEFAULT_PROCESSED_DATA_DIR,
    *,
    schema_versions: Sequence[str] = (
        SCHEMA_V1_63D,
        SCHEMA_V2_GEOM_84D,
        SCHEMA_V2_GEOM_HANDEDNESS_86D,
    ),
    seed: int = 42,
    train_sessions: Optional[Sequence[str]] = None,
    val_sessions: Optional[Sequence[str]] = None,
    test_sessions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate raw sessions, build grouped splits, and export versioned NPZ files."""
    records, diagnostics = load_raw_sessions(raw_root)
    if train_sessions is not None or val_sessions is not None or test_sessions is not None:
        if not (train_sessions and val_sessions and test_sessions):
            raise ValueError("Must specify train_sessions, val_sessions, and test_sessions together")
        splits = assign_explicit_session_splits(
            records,
            train_sessions=train_sessions,
            val_sessions=val_sessions,
            test_sessions=test_sessions,
        )
        grouping_strategy = "explicit_session_reserved_test"
    else:
        splits = assign_grouped_splits(records, seed=seed)
        grouping_strategy = (
            "participant_grouped"
            if diagnostics["participant_count"] >= 3
            else "session_grouped"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exported_files: Dict[str, str] = {}
    for schema in schema_versions:
        dim = FEATURE_DIMS_BY_SCHEMA[schema]
        arrays: Dict[str, Any] = {
            "class_names": np.array(TRAINABLE_GESTURE_CLASSES),
            "feature_schema_version": np.array(schema),
        }
        for split_name, split_recs in splits.items():
            x_list = [
                extract_feature_vector(
                    r.raw_landmarks,
                    schema,
                    handedness=r.handedness,
                    image_width=r.image_width,
                    image_height=r.image_height,
                )
                for r in split_recs
            ]
            y_list = [CLASS_TO_INDEX[r.gesture_label] for r in split_recs]
            arrays[f"X_{split_name}"] = (
                np.stack(x_list).astype(np.float32)
                if x_list
                else np.empty((0, dim), dtype=np.float32)
            )
            arrays[f"y_{split_name}"] = np.array(y_list, dtype=np.int64)
            arrays[f"sessions_{split_name}"] = np.array([r.session_id for r in split_recs])

        npz_path = out_path / f"dataset_{schema}.npz"
        np.savez(npz_path, **arrays)
        exported_files[schema] = str(npz_path)

    split_summary = {
        name: {
            "sample_count": len(recs),
            "sessions": sorted({r.session_id for r in recs}),
            "participants": sorted({r.participant_id for r in recs}),
            "class_distribution": dict(Counter(r.gesture_label for r in recs)),
        }
        for name, recs in splits.items()
    }

    manifest = {
        "project": "NRL_ARGUS",
        "seed": seed,
        "diagnostics": diagnostics,
        "splits": split_summary,
        "exported_files": exported_files,
        "grouping_strategy": grouping_strategy,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
