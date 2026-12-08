"""Compare Hand V2 (104D MLP), Exp V3, Geometric Directional & MediaPipe Gesture Recognizer."""

import json
from pathlib import Path
import sys
from typing import Any, Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import DEFAULT_RAW_DATA_DIR, TRAINABLE_GESTURE_CLASSES, load_raw_sessions
from src.hand.geometric_baseline import (
    DEFAULT_MP_GESTURE_TASK_PATH,
    MediaPipeGestureRecognizerAdapter,
    classify_hand_geometric_directional,
)
from src.hand.geometry_features import extract_feature_vector
from src.hand.model import (
    DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    apply_checkpoint_standardization,
    load_hand_checkpoint,
)
from src.hand.training import compute_classification_metrics

OUT_REPORT = Path("reports/hand_p10_baseline_comparison.json")


def evaluate_mlp_on_session(ckpt_path: Path, recs: list) -> Dict[str, Any]:
    model, payload = load_hand_checkpoint(ckpt_path)
    schema = payload["feature_schema_version"]
    cls_names = list(payload["class_names"])
    idx_map = {c: i for i, c in enumerate(cls_names)}
    X = np.stack(
        [
            extract_feature_vector(
                np.array(r.raw_landmarks, dtype=np.float32),
                schema_version=schema,
                handedness=r.handedness,
                image_width=r.image_width,
                image_height=r.image_height,
            )
            for r in recs
        ]
    )
    X_in = apply_checkpoint_standardization(X, payload)
    y_true = np.array([idx_map[r.gesture_label] for r in recs], dtype=np.int64)
    with torch.no_grad():
        preds = torch.argmax(model(torch.tensor(X_in, dtype=torch.float32)), dim=1).numpy()
    m = compute_classification_metrics(y_true, preds, cls_names)
    return {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "open_palm_recall": m["per_class"]["open_palm"]["recall"],
        "closed_fist_recall": m["per_class"]["closed_fist"]["recall"],
        "other_hand_recall": m["per_class"]["other_hand"]["recall"],
    }


def evaluate_geometric_on_session(recs: list) -> Dict[str, Any]:
    cls_names = list(TRAINABLE_GESTURE_CLASSES)
    idx_map = {c: i for i, c in enumerate(cls_names)}
    y_true = np.array([idx_map[r.gesture_label] for r in recs], dtype=np.int64)
    preds = []
    for r in recs:
        res = classify_hand_geometric_directional(
            r.raw_landmarks, image_width=r.image_width, image_height=r.image_height
        )
        preds.append(idx_map.get(res.label.value, idx_map["other_hand"]))
    m = compute_classification_metrics(y_true, np.array(preds, dtype=np.int64), cls_names)
    return {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "open_palm_recall": m["per_class"]["open_palm"]["recall"],
        "closed_fist_recall": m["per_class"]["closed_fist"]["recall"],
        "other_hand_recall": m["per_class"]["other_hand"]["recall"],
        "point_left_recall": m["per_class"]["point_left"]["recall"],
        "point_right_recall": m["per_class"]["point_right"]["recall"],
    }


def main() -> int:
    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    s05 = [r for r in recs if r.session_id == "20261206_s05"]
    s06 = [r for r in recs if r.session_id == "20261206_s06"]

    mp_adapter = MediaPipeGestureRecognizerAdapter(DEFAULT_MP_GESTURE_TASK_PATH)
    mp_ok = mp_adapter.initialize()

    report: Dict[str, Any] = {
        "default_promoted_model": str(DEFAULT_V2_SELECTED_CHECKPOINT_PATH),
        "v3_auto_promoted": False,
        "mediapipe_gesture_recognizer": {
            "available_locally": mp_ok,
            "status_reason": mp_adapter.status_reason,
            "limitation": "Built-in categories cover Open_Palm/Closed_Fist/Pointing_Up only; no point_left/right/down support",
        },
        "s05_dev_val": {
            "hand_v2_104d_default": evaluate_mlp_on_session(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s05),
            "geometric_directional": evaluate_geometric_on_session(s05),
        },
        "s06_reserved_readonly": {
            "hand_v2_104d_default": evaluate_mlp_on_session(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s06),
            "geometric_directional": evaluate_geometric_on_session(s06),
        },
    }
    v3_exp = Path("models/hand_v3/hand_mlp_v3_exp.pt")
    if v3_exp.is_file():
        report["s05_dev_val"]["hand_v3_exp_unpromoted"] = evaluate_mlp_on_session(v3_exp, s05)

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
