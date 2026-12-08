"""Compare Hand V2 vs ARGUS Motion V4 Hybrid on false-movement & STOP recall (s05 & s06 readonly)."""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.control.commands import WheelchairCommand
from src.hand.base import HandGestureLabel
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.dataset import DEFAULT_RAW_DATA_DIR, load_raw_sessions
from src.hand.motion_v4 import ARGUSMotionV4Hybrid
from src.hand.training import MOVEMENT_CLASS_NAMES, NON_MOVEMENT_CLASS_NAMES, evaluate_checkpoint
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH, load_hand_checkpoint
from src.hand.geometry_features import extract_feature_vector

OUT_REPORT = Path("reports/motion_v4_evaluation.json")


def _eval_v4_on_session(recs: list, *, require_geo_agreement: bool) -> Dict[str, Any]:
    v4 = ARGUSMotionV4Hybrid(
        move_hysteresis_frames=1,  # Per-sample shuffled session -> test single-frame decision parity
        camera_mirrored=False,
    )
    assert v4.initialize()
    non_move_total = 0
    false_move_cnt = 0
    stop_gt = 0
    stop_ok = 0
    dir_gt = 0
    dir_ok = 0

    for i, r in enumerate(recs):
        v4.reset_estop()
        v4._move_started_s = None
        lm = HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=np.array(r.raw_landmarks, dtype=np.float32),
            normalized_features=None,
            handedness=r.handedness,
            handedness_score=0.95,
            timestamp_ms=i * 40,
            inference_latency_ms=1.0,
        )
        dec = v4.step(
            lm,
            image_width=r.image_width,
            image_height=r.image_height,
            now_s=float(i) * 0.04,
            armed=True,
            require_geo_agreement_for_movement=require_geo_agreement,
        )
        if r.gesture_label in NON_MOVEMENT_CLASS_NAMES:
            non_move_total += 1
            if dec.command != WheelchairCommand.STOP:
                false_move_cnt += 1
        if r.gesture_label in ("open_palm", "closed_fist"):
            stop_gt += 1
            if dec.command == WheelchairCommand.STOP:
                stop_ok += 1
        if r.gesture_label in MOVEMENT_CLASS_NAMES:
            dir_gt += 1
            if dec.gesture.value == r.gesture_label:
                dir_ok += 1

    return {
        "samples": len(recs),
        "false_movement_count": false_move_cnt,
        "false_movement_rate": round(false_move_cnt / max(1, non_move_total), 4),
        "stop_safety_rate": round(stop_ok / max(1, stop_gt), 4),
        "directional_recall": round(dir_ok / max(1, dir_gt), 4),
    }


def benchmark_motion_v4_transition_latency(recs: list) -> Dict[str, Any]:
    """Measure deterministic sequential transition latency (STOP -> MOVE onset and MOVE -> STOP halt)."""
    v4 = ARGUSMotionV4Hybrid(move_hysteresis_frames=3, camera_mirrored=False)
    assert v4.initialize()
    up_rec = next((r for r in recs if r.gesture_label == "point_up"), None)
    palm_rec = next((r for r in recs if r.gesture_label == "open_palm"), None)
    fist_rec = next((r for r in recs if r.gesture_label == "closed_fist"), None)
    if up_rec is None or palm_rec is None or fist_rec is None:
        return {"available": False}

    def _lm(rec, ts_s: float) -> HandLandmarkResult:
        return HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=np.array(rec.raw_landmarks, dtype=np.float32),
            normalized_features=None,
            handedness=rec.handedness,
            handedness_score=0.95,
            timestamp_ms=int(round(ts_s * 1000.0)),
            inference_latency_ms=1.0,
        )

    dt = 0.04  # 25 Hz stream
    t = 0.0
    move_onset_frames = None
    for i in range(1, 8):
        t += dt
        dec = v4.step(_lm(up_rec, t), image_width=up_rec.image_width, image_height=up_rec.image_height, now_s=t, armed=True)
        if dec.command == WheelchairCommand.FORWARD and move_onset_frames is None:
            move_onset_frames = i

    t += dt
    dec_palm = v4.step(_lm(palm_rec, t), image_width=palm_rec.image_width, image_height=palm_rec.image_height, now_s=t, armed=True)
    stop_palm_frames = 1 if dec_palm.command == WheelchairCommand.STOP else None

    # Re-engage movement, then test closed_fist E-STOP transition latency
    for _ in range(4):
        t += dt
        v4.step(_lm(up_rec, t), image_width=up_rec.image_width, image_height=up_rec.image_height, now_s=t, armed=True)
    t += dt
    dec_fist = v4.step(_lm(fist_rec, t), image_width=fist_rec.image_width, image_height=fist_rec.image_height, now_s=t, armed=True)
    estop_fist_frames = 1 if (dec_fist.command == WheelchairCommand.STOP and dec_fist.emergency_stop) else None

    return {
        "available": True,
        "stream_period_ms": dt * 1000.0,
        "move_onset_hysteresis_frames": move_onset_frames,
        "move_onset_latency_ms": round((move_onset_frames or 0) * dt * 1000.0, 1),
        "open_palm_stop_frames": stop_palm_frames,
        "open_palm_stop_latency_ms": round((stop_palm_frames or 0) * dt * 1000.0, 1),
        "closed_fist_estop_frames": estop_fist_frames,
        "closed_fist_estop_latency_ms": round((estop_fist_frames or 0) * dt * 1000.0, 1),
    }


def main() -> int:
    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    s05 = [r for r in recs if r.session_id == "20261206_s05"]
    s06 = [r for r in recs if r.session_id == "20261206_s06"]

    _, payload = load_hand_checkpoint(DEFAULT_V2_SELECTED_CHECKPOINT_PATH)
    schema = payload["feature_schema_version"]
    cls_names = list(payload["class_names"])
    idx_map = {c: i for i, c in enumerate(cls_names)}

    def _v2_eval(sub: list) -> Dict[str, Any]:
        X = np.stack([extract_feature_vector(np.array(r.raw_landmarks, dtype=np.float32), schema_version=schema) for r in sub])
        y = np.array([idx_map[r.gesture_label] for r in sub], dtype=np.int64)
        ev = evaluate_checkpoint(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, X, y)["metrics"]
        return {
            "accuracy": ev["accuracy"],
            "macro_f1": ev["macro_f1"],
            "raw_false_movement_rate": ev["false_movement_intent"]["raw_false_movement_rate"],
            "gated_false_movement_rate": ev["false_movement_intent"]["gated_false_movement_rate"],
        }

    report = {
        "experiment": "ARGUS_Motion_V4_hybrid_evaluation",
        "preserved_v2_default": str(DEFAULT_V2_SELECTED_CHECKPOINT_PATH),
        "v4_auto_promoted": False,
        "cross_user_generalization_note": "s05/s06 belong to single participant p001 only; NOT cross-user accuracy.",
        "transition_latency": benchmark_motion_v4_transition_latency(s06),
        "s05_dev": {
            "v2_baseline": _v2_eval(s05),
            "v4_hybrid_strict_geo_agree": _eval_v4_on_session(s05, require_geo_agreement=True),
            "v4_stop_priority_no_dir_agree": _eval_v4_on_session(s05, require_geo_agreement=False),
        },
        "s06_reserved_readonly": {
            "v2_baseline": _v2_eval(s06),
            "v4_hybrid_strict_geo_agree": _eval_v4_on_session(s06, require_geo_agreement=True),
            "v4_stop_priority_no_dir_agree": _eval_v4_on_session(s06, require_geo_agreement=False),
        },
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
