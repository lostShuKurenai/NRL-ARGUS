"""Dev-only audit & experimental V3 hand gesture candidate comparison (s01..s05 LOSO CV).

Strictly preserves `models/hand_v2/` and excludes reserved `20261206_s06` from all
tuning, augmentation, and selection. Does NOT auto-promote experimental V3.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import DEFAULT_RAW_DATA_DIR, HandSampleRecord, TRAINABLE_GESTURE_CLASSES, load_raw_sessions
from src.hand.geometry_features import SCHEMA_V3_FLEX_GEOM_104D, extract_feature_vector
from src.hand.training import (
    TrainingConfig,
    compare_v2_candidates_with_session_cv,
    train_hand_classifier,
)

RESERVED_SESSION = "20261206_s06"
VAL_SESSION = "20261206_s05"
OUT_MODEL_PATH = Path("models/hand_v3/hand_mlp_v3_exp.pt")
OUT_REPORT_PATH = Path("reports/hand_v3_dev_experiment.json")


def _augment_landmark_sample(
    landmarks: np.ndarray,
    label: str,
    rng: np.random.Generator,
    *,
    mirror: bool,
    angle_deg: float,
    scale_xy: float,
    jitter_std: float,
) -> Tuple[np.ndarray, str]:
    """Generate a physically valid augmented landmark sample."""
    pts = np.array(landmarks, dtype=np.float32, copy=True)
    new_label = label

    if mirror:
        pts[:, 0] = 1.0 - pts[:, 0]
        if label == "point_left":
            new_label = "point_right"
        elif label == "point_right":
            new_label = "point_left"

    center = np.mean(pts[:, :2], axis=0, keepdims=True)
    rel = pts[:, :2] - center
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts[:, :2] = (rel @ rot.T) * scale_xy + center
    pts[:, 0] += rng.normal(0.0, jitter_std, size=len(pts)).astype(np.float32)
    pts[:, 1] += rng.normal(0.0, jitter_std, size=len(pts)).astype(np.float32)
    pts[:, 2] += rng.normal(0.0, jitter_std * 0.5, size=len(pts)).astype(np.float32)
    return pts, new_label


def _build_feature_matrix(records: Sequence[HandSampleRecord], class_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx_map = {c: i for i, c in enumerate(class_names)}
    X = np.stack(
        [
            extract_feature_vector(
                np.array(r.raw_landmarks, dtype=np.float32),
                SCHEMA_V3_FLEX_GEOM_104D,
                handedness=r.handedness,
                image_width=r.image_width,
                image_height=r.image_height,
            )
            for r in records
        ]
    ).astype(np.float32)
    y = np.array([idx_map[r.gesture_label] for r in records], dtype=np.int64)
    s = np.array([r.session_id for r in records])
    return X, y, s


def _build_augmented_train_set(
    records: Sequence[HandSampleRecord],
    class_names: Sequence[str],
    *,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_map = {c: i for i, c in enumerate(class_names)}
    feats: List[np.ndarray] = []
    labels: List[int] = []

    for r in records:
        lm = np.array(r.raw_landmarks, dtype=np.float32)
        feats.append(
            extract_feature_vector(
                lm,
                SCHEMA_V3_FLEX_GEOM_104D,
                handedness=r.handedness,
                image_width=r.image_width,
                image_height=r.image_height,
            )
        )
        labels.append(idx_map[r.gesture_label])

        # Variant 1: Horizontal mirror (left<->right directional label swap)
        aug_lm1, aug_lbl1 = _augment_landmark_sample(
            lm,
            r.gesture_label,
            rng,
            mirror=True,
            angle_deg=float(rng.uniform(-5.0, 5.0)),
            scale_xy=float(rng.uniform(0.95, 1.05)),
            jitter_std=0.003,
        )
        feats.append(
            extract_feature_vector(
                aug_lm1,
                SCHEMA_V3_FLEX_GEOM_104D,
                image_width=r.image_width,
                image_height=r.image_height,
            )
        )
        labels.append(idx_map[aug_lbl1])

        # Variant 2: Mild in-plane rotation + landmark jitter (no mirror)
        aug_lm2, aug_lbl2 = _augment_landmark_sample(
            lm,
            r.gesture_label,
            rng,
            mirror=False,
            angle_deg=float(rng.uniform(-9.0, 9.0)),
            scale_xy=float(rng.uniform(0.92, 1.08)),
            jitter_std=0.004,
        )
        feats.append(
            extract_feature_vector(
                aug_lm2,
                SCHEMA_V3_FLEX_GEOM_104D,
                image_width=r.image_width,
                image_height=r.image_height,
            )
        )
        labels.append(idx_map[aug_lbl2])

    return np.stack(feats).astype(np.float32), np.array(labels, dtype=np.int64)


def run_dev_experiment() -> Dict[str, Any]:
    torch.set_num_threads(4)
    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    dev_recs = [r for r in recs if r.session_id != RESERVED_SESSION]
    class_names = list(TRAINABLE_GESTURE_CLASSES)
    dev_sessions = sorted({r.session_id for r in dev_recs})

    X_raw, y_raw, s_raw = _build_feature_matrix(dev_recs, class_names)

    candidates: List[Tuple[str, bool, TrainingConfig]] = [
        (
            "v2_baseline_104d_noaug",
            False,
            TrainingConfig(
                seed=42,
                batch_size=32,
                epochs=90,
                lr=1e-3,
                weight_decay=1e-3,
                patience=16,
                hidden_dims=(128, 64),
                dropout=0.30,
                use_layernorm=False,
                standardize_features=True,
                label_smoothing=0.05,
                lr_scheduler="cosine",
                model_variant="v2_baseline_104d_noaug",
            ),
        ),
        (
            "v3_exp_aug_ls001_mlp128_64",
            True,
            TrainingConfig(
                seed=42,
                batch_size=64,
                epochs=80,
                lr=1e-3,
                weight_decay=1e-3,
                patience=14,
                hidden_dims=(128, 64),
                dropout=0.25,
                use_layernorm=False,
                standardize_features=True,
                label_smoothing=0.01,
                lr_scheduler="cosine",
                model_variant="v3_exp_aug_ls001_mlp128_64",
            ),
        ),
        (
            "v3_exp_aug_ln_ls001_mlp192_96",
            True,
            TrainingConfig(
                seed=42,
                batch_size=64,
                epochs=80,
                lr=1e-3,
                weight_decay=1e-3,
                patience=14,
                hidden_dims=(192, 96),
                dropout=0.25,
                use_layernorm=True,
                standardize_features=True,
                label_smoothing=0.01,
                lr_scheduler="cosine",
                model_variant="v3_exp_aug_ln_ls001_mlp192_96",
            ),
        ),
    ]

    results: Dict[str, Any] = {}
    best_cand = None
    best_score = (-1.0, -1.0, -1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, use_aug, cfg in candidates:
            folds: List[Dict[str, Any]] = []
            for val_sess in dev_sessions:
                val_mask = s_raw == val_sess
                tr_recs = [r for r in dev_recs if r.session_id != val_sess]
                if use_aug:
                    X_tr, y_tr = _build_augmented_train_set(tr_recs, class_names, seed=42)
                else:
                    X_tr, y_tr = X_raw[~val_mask], y_raw[~val_mask]
                res = train_hand_classifier(
                    X_tr,
                    y_tr,
                    X_raw[val_mask],
                    y_raw[val_mask],
                    schema_version=SCHEMA_V3_FLEX_GEOM_104D,
                    checkpoint_path=Path(tmpdir) / f"{name}_{val_sess}.pt",
                    class_names=class_names,
                    config=cfg,
                )
                vm = res["validation_metrics"]
                fmi = vm["false_movement_intent"]
                folds.append(
                    {
                        "val_session": val_sess,
                        "accuracy": vm["accuracy"],
                        "macro_f1": vm["macro_f1"],
                        "open_palm_recall": vm["per_class"]["open_palm"]["recall"],
                        "open_palm_f1": vm["per_class"]["open_palm"]["f1"],
                        "closed_fist_recall": vm["per_class"]["closed_fist"]["recall"],
                        "other_hand_recall": vm["per_class"]["other_hand"]["recall"],
                        "raw_false_movement_rate": fmi["raw_false_movement_rate"],
                        "gated_false_movement_rate": fmi["gated_false_movement_rate"],
                        "accepted_coverage": fmi["accepted_coverage"],
                    }
                )
            summary = {
                "mean_accuracy": round(statistics.mean(f["accuracy"] for f in folds), 4),
                "mean_macro_f1": round(statistics.mean(f["macro_f1"] for f in folds), 4),
                "mean_open_palm_recall": round(statistics.mean(f["open_palm_recall"] for f in folds), 4),
                "mean_closed_fist_recall": round(statistics.mean(f["closed_fist_recall"] for f in folds), 4),
                "mean_other_hand_recall": round(statistics.mean(f["other_hand_recall"] for f in folds), 4),
                "mean_accepted_coverage": round(statistics.mean(f["accepted_coverage"] for f in folds), 4),
                "mean_gated_false_movement_rate": round(statistics.mean(f["gated_false_movement_rate"] for f in folds), 4),
            }
            results[name] = {
                "use_landmark_augmentation": use_aug,
                "dev_loso_summary": summary,
                "folds": folds,
            }
            score = (
                summary["mean_macro_f1"],
                -summary["mean_gated_false_movement_rate"],
                summary["mean_accuracy"],
            )
            if use_aug and score > best_score:
                best_score = score
                best_cand = (name, cfg)

    assert best_cand is not None
    sel_name, sel_cfg = best_cand
    tr_final_recs = [r for r in dev_recs if r.session_id != VAL_SESSION]
    val_final_recs = [r for r in dev_recs if r.session_id == VAL_SESSION]
    X_tr_f, y_tr_f = _build_augmented_train_set(tr_final_recs, class_names, seed=42)
    X_val_f, y_val_f, _ = _build_feature_matrix(val_final_recs, class_names)

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_train = train_hand_classifier(
        X_tr_f,
        y_tr_f,
        X_val_f,
        y_val_f,
        schema_version=SCHEMA_V3_FLEX_GEOM_104D,
        checkpoint_path=OUT_MODEL_PATH,
        class_names=class_names,
        config=sel_cfg,
    )

    report = {
        "experiment": "hand_v3_dev_only_experimental_audit",
        "protocol": "strict_dev_loso_cv_s01_to_s05_only_reserved_s06_untouched",
        "dev_samples_count": len(dev_recs),
        "dev_sessions": dev_sessions,
        "reserved_test_excluded": RESERVED_SESSION,
        "promoted_as_default": False,
        "promotion_status": "EXPERIMENTAL_DEV_ONLY_PRESERVES_V2_DEFAULT",
        "selected_v3_experimental_candidate": sel_name,
        "experimental_checkpoint": str(OUT_MODEL_PATH),
        "candidates": results,
        "s05_early_stop_summary": {k: v for k, v in final_train.items() if k != "history"},
    }
    OUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_dev_experiment()
    print(json.dumps({
        "selected": rep["selected_v3_experimental_candidate"],
        "checkpoint": rep["experimental_checkpoint"],
        "promoted_as_default": rep["promoted_as_default"],
        "summaries": {k: v["dev_loso_summary"] for k, v in rep["candidates"].items()},
    }, indent=2))
