"""Evaluate Hand V2, Hand V3, Motion V4, safety invariants, and 70-trial simulator replay (P13-I)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_motion_v4 import _eval_v4_on_session, benchmark_motion_v4_transition_latency
from scripts.run_hand_simulator_live import ALL_SEVEN_CLASSES, compute_confusion_and_metrics
from scripts.run_multimodal import resolve_dry_run_motor_packet
from src.camera.base import CameraFrame, CameraStatus
from src.control.commands import WheelchairCommand
from src.fusion import MultimodalSafetyStateMachine, StateMachineConfig
from src.hand.base import HandGestureLabel, HandPrediction
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.dataset import DEFAULT_RAW_DATA_DIR, load_raw_sessions
from src.hand.geometry_features import extract_feature_vector
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH, load_hand_checkpoint
from src.hand.motion_v4 import ARGUSMotionV4Hybrid, mirror_correct_landmarks
from src.hand.training import evaluate_checkpoint
from src.hardware import DryRunMotorDriver
from src.sim import DifferentialDriveSimulator, SimulatorConfig, step_hand_only_simulator

DEFAULT_V3_HAND_CKPT = Path("models/hand_v3/hand_mlp_v3_exp.pt")
OUT_PATH = Path("reports/P13_HAND_SIMULATOR_VALIDATION.json")


def _eval_mlp(ckpt: Path, recs: list) -> Dict[str, Any]:
    if not ckpt.is_file():
        return {"available": False, "path": str(ckpt)}
    _, payload = load_hand_checkpoint(ckpt)
    schema = str(payload["feature_schema_version"])
    cls_names = list(payload["class_names"])
    idx_map = {c: i for i, c in enumerate(cls_names)}
    X = np.stack([extract_feature_vector(np.array(r.raw_landmarks, dtype=np.float32), schema_version=schema) for r in recs])
    y = np.array([idx_map[r.gesture_label] for r in recs], dtype=np.int64)
    ev = evaluate_checkpoint(ckpt, X, y)["metrics"]
    return {
        "available": True,
        "checkpoint": str(ckpt),
        "accuracy": ev["accuracy"],
        "macro_f1": ev["macro_f1"],
        "raw_false_movement_rate": ev["false_movement_intent"]["raw_false_movement_rate"],
        "gated_false_movement_rate": ev["false_movement_intent"]["gated_false_movement_rate"],
    }


def _run_70_trial_offline_sim(s06: list) -> Dict[str, Any]:
    """Run deterministic 70-trial (10/class from reserved s06) end-to-end Motion V4 + Simulator validation."""
    mv4 = ARGUSMotionV4Hybrid(v2_checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH, move_hysteresis_frames=1, camera_mirrored=False)
    assert mv4.initialize()
    sm = MultimodalSafetyStateMachine(StateMachineConfig(temporal_confirmation_s=0.0))
    sim = DifferentialDriveSimulator(SimulatorConfig())
    driver = DryRunMotorDriver()

    trials: List[Dict[str, Any]] = []
    t_s = 10.0
    physical_stop_violations = 0
    last_distance = 0.0
    for cls_name in ALL_SEVEN_CLASSES:
        pool = [r for r in s06 if r.gesture_label == cls_name]
        for k in range(10):
            rec = pool[k % len(pool)]
            mv4.reset()
            sm.reset_emergency_stop(now_s=t_s)
            sm.disarm()
            sm.arm()
            t_s += 0.1
            lm = HandLandmarkResult(
                hand_detected=True,
                valid=True,
                landmarks=np.array(rec.raw_landmarks, dtype=np.float32),
                normalized_features=None,
                handedness=rec.handedness,
                handedness_score=0.95,
                timestamp_ms=int(t_s * 1000),
                inference_latency_ms=1.0,
            )
            dec = mv4.step(lm, image_width=rec.image_width, image_height=rec.image_height, now_s=t_s, armed=True, require_geo_agreement_for_movement=False)
            pred = HandPrediction(gesture=dec.gesture, confidence=dec.confidence, timestamp_s=t_s, hand_detected=True, valid=not dec.ood_rejected)
            frame = CameraFrame(data=np.zeros((rec.image_height, rec.image_width, 3), dtype=np.uint8), width=rec.image_width, height=rec.image_height, timestamp_s=t_s, frame_id=len(trials), status=CameraStatus.OK)
            sm_dec, sim_state = step_hand_only_simulator(sm, sim, frame=frame, hand_prediction=pred, hand_model_available=True, dt_s=0.05, now_s=t_s)
            last_distance = sim_state.distance_traveled_m
            driver.send_command(resolve_dry_run_motor_packet(sm_dec.enforced_packet, t_s))
            if driver.current_command != WheelchairCommand.STOP:
                physical_stop_violations += 1
            false_mv = cls_name in ("open_palm", "closed_fist", "other_hand") and sim_state.active_command in (
                WheelchairCommand.FORWARD, WheelchairCommand.BACKWARD, WheelchairCommand.LEFT, WheelchairCommand.RIGHT
            )
            trials.append({
                "trial": len(trials) + 1,
                "true_label": cls_name,
                "predicted_label": dec.gesture.value if dec.gesture.value in ALL_SEVEN_CLASSES else "other_hand",
                "confidence": round(dec.confidence, 4),
                "accepted_command": sim_state.active_command.value,
                "false_movement_activation": false_mv,
                "stop_latency_ms": (50.0 if cls_name in ("open_palm", "closed_fist") and sim_state.active_command == WheelchairCommand.STOP else None),
            })

    summary = compute_confusion_and_metrics(trials)
    summary["physical_motor_stop_violations"] = physical_stop_violations
    summary["simulator_distance_traveled_m"] = round(last_distance, 4)
    summary["source"] = "OFFLINE_RESERVED_SESSION_S06_70_TRIALS"
    return summary


def _verify_safety_edge_cases(s06: list) -> Dict[str, bool]:
    mv4 = ARGUSMotionV4Hybrid(v2_checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH, move_hysteresis_frames=1, camera_mirrored=False)
    assert mv4.initialize()
    left_rec = next(r for r in s06 if r.gesture_label == "point_left")
    pts_left = np.array(left_rec.raw_landmarks, dtype=np.float32)

    # 1. Left/right mirror correction round-trip
    mirrored_pts = pts_left.copy()
    mirrored_pts[:, 0] = 1.0 - mirrored_pts[:, 0]
    restored_pts, swapped_h = mirror_correct_landmarks(mirrored_pts, handedness="Right", camera_mirrored=True)
    mirror_ok = bool(np.allclose(restored_pts, pts_left, atol=1e-5) and swapped_h == "Left")

    # 2. Multi-hand ambiguity -> STOP
    lm_multi = HandLandmarkResult(hand_detected=True, valid=True, landmarks=pts_left, normalized_features=None, handedness=left_rec.handedness, handedness_score=0.95, timestamp_ms=100, inference_latency_ms=1.0, hand_count=2)
    dec_multi = mv4.step(lm_multi, now_s=1.0, armed=True)
    multi_hand_stop = dec_multi.command == WheelchairCommand.STOP and dec_multi.reason == "multi_hand_ambiguity_stop"

    # 3. Hand disappearance -> STOP
    dec_gone = mv4.step(HandLandmarkResult(hand_detected=False, valid=True, landmarks=None, normalized_features=None, handedness=None, handedness_score=None, timestamp_ms=120, inference_latency_ms=1.0, hand_count=0), now_s=1.1, armed=True)
    disappear_stop = dec_gone.command == WheelchairCommand.STOP

    return {
        "mirror_correction_verified": mirror_ok,
        "multi_hand_ambiguity_stop": multi_hand_stop,
        "sudden_disappearance_stop": disappear_stop,
    }


def main() -> int:
    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    s05 = [r for r in recs if r.session_id == "20261206_s05"]
    s06 = [r for r in recs if r.session_id == "20261206_s06"]

    report = {
        "report_id": "P13_HAND_SIMULATOR_VALIDATION",
        "preserved_default_checkpoint": str(DEFAULT_V2_SELECTED_CHECKPOINT_PATH),
        "single_participant_note": "Offline sessions s05/s06 belong to single participant p001 only; NOT cross-user generalization.",
        "live_human_note": "Offline reserved-session & synthetic edge-case evaluation; zero live webcam fabrication.",
        "s05_dev": {
            "hand_v2": _eval_mlp(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s05),
            "hand_v3_exp": _eval_mlp(DEFAULT_V3_HAND_CKPT, s05),
            "motion_v4_strict_geo": _eval_v4_on_session(s05, require_geo_agreement=True),
            "motion_v4_stop_priority": _eval_v4_on_session(s05, require_geo_agreement=False),
        },
        "s06_reserved_readonly": {
            "hand_v2": _eval_mlp(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, s06),
            "hand_v3_exp": _eval_mlp(DEFAULT_V3_HAND_CKPT, s06),
            "motion_v4_strict_geo": _eval_v4_on_session(s06, require_geo_agreement=True),
            "motion_v4_stop_priority": _eval_v4_on_session(s06, require_geo_agreement=False),
        },
        "transition_latency": benchmark_motion_v4_transition_latency(s06),
        "safety_edge_cases": _verify_safety_edge_cases(s06),
        "guided_70_trial_offline_sim": _run_70_trial_offline_sim(s06),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
