"""Deterministic full-pipeline replay harness comparing PyTorch vs ONNX gaze & calibration parity."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze import GazeInferenceConfig, GazeInferenceEngine, extract_screen_feature_vector
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    compare_screen_calibrators,
)
from tests.test_eye_and_gaze import _mock_face_landmarks


def run_deterministic_replay() -> Dict[str, Any]:
    """Replay identical calibration + validation sequence through PyTorch and ONNX full pipelines."""
    pairs = (
        ("ds_cnn_full", "gazenet_ds_cnn_full", "gazenet_ds_cnn_onnx"),
        ("mobilenetv3_full", "gazenet_mobilenetv3_full", "gazenet_mobilenetv3_onnx"),
    )
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    # Build deterministic 9-pt fit + 4-pt validation frames varying horizontal/vertical iris & head pose
    seq_fit: List[tuple[np.ndarray, Any, FaceLandmarkResult, tuple[float, float]]] = []
    seq_val: List[tuple[np.ndarray, Any, FaceLandmarkResult, tuple[float, float]]] = []
    for split, target_list, dst in (("fit", NINE_POINT_SCREEN_TARGETS, seq_fit), ("val", INDEPENDENT_VALIDATION_TARGETS, seq_val)):
        for _, tx, ty in target_list:
            for rep in range(4):
                dx = (tx - 0.5) * 0.032 + (rep - 1.5) * 0.0008
                dy = (ty - 0.5) * 0.022 + (rep - 1.5) * 0.0005
                lms = _mock_face_landmarks(iris_x_offset=dx, iris_y_offset=dy, ear_height=0.024)
                geom = extract_eye_geometry(lms, image_width=640, image_height=480)
                f_res = FaceLandmarkResult(face_detected=True, valid=True, eye_geometry=geom, timestamp_ms=100, inference_latency_ms=1.0)
                dst.append((img, lms, f_res, (float(tx), float(ty))))

    report: Dict[str, Any] = {"replay_type": "DETERMINISTIC_IDENTICAL_FRAMES", "pairs": {}}
    for family, be_pt, be_onnx in pairs:
        eng_pt = GazeInferenceEngine(GazeInferenceConfig(backend=be_pt, allow_geometric_fallback=False, cpu_threads=2))
        eng_ox = GazeInferenceEngine(GazeInferenceConfig(backend=be_onnx, allow_geometric_fallback=False, cpu_threads=2))
        assert eng_pt.initialize() and eng_ox.initialize(), f"Failed init for {family}"

        raw_angle_diffs: List[float] = []
        screen_xy_diffs: List[float] = []
        outputs: Dict[str, Dict[str, Any]] = {}

        for tag, eng in (("pytorch", eng_pt), ("onnx", eng_ox)):
            f_vecs, f_xy, v_vecs, v_xy = [], [], [], []
            raw_yp = []
            for frame_bgr, raw_lm, f_res, txy in seq_fit:
                out = eng.predict(frame_bgr, f_res, eye_state=EyeState.OPEN, raw_face_landmarks=raw_lm)
                raw_yp.append([float(out.yaw_rad or 0.0), float(out.pitch_rad or 0.0)])
                f_vecs.append(extract_screen_feature_vector(f_res, out, include_geom_with_neural=True))
                f_xy.append(txy)
            for frame_bgr, raw_lm, f_res, txy in seq_val:
                out = eng.predict(frame_bgr, f_res, eye_state=EyeState.OPEN, raw_face_landmarks=raw_lm)
                raw_yp.append([float(out.yaw_rad or 0.0), float(out.pitch_rad or 0.0)])
                v_vecs.append(extract_screen_feature_vector(f_res, out, include_geom_with_neural=True))
                v_xy.append(txy)

            comp = compare_screen_calibrators(
                np.array(f_vecs, dtype=np.float32),
                np.array(f_xy, dtype=np.float32),
                np.array(v_vecs, dtype=np.float32),
                np.array(v_xy, dtype=np.float32),
                filter_outliers=False,
                gaze_backend=eng.active_backend,
            )
            preds_val = comp["calibrator_object"].predict(np.array(v_vecs, dtype=np.float32))
            bm = comp["best_metrics"]
            outputs[tag] = {
                "raw_yp": np.asarray(raw_yp, dtype=np.float64),
                "preds_val": np.asarray(preds_val, dtype=np.float64),
                "selected_calibrator": comp["selected_calibrator"],
                "rmse_norm": bm.screen_rmse_norm,
                "h_rmse": bm.horizontal_rmse_norm,
                "v_rmse": bm.vertical_rmse_norm,
            }

        raw_angle_diffs = np.max(np.abs(outputs["pytorch"]["raw_yp"] - outputs["onnx"]["raw_yp"]), axis=1).tolist()
        screen_xy_diffs = np.max(np.abs(outputs["pytorch"]["preds_val"] - outputs["onnx"]["preds_val"]), axis=1).tolist()
        report["pairs"][family] = {
            "max_raw_angle_diff_rad": float(np.max(raw_angle_diffs)),
            "max_calibrated_xy_diff_norm": float(np.max(screen_xy_diffs)),
            "pytorch_selected": outputs["pytorch"]["selected_calibrator"],
            "onnx_selected": outputs["onnx"]["selected_calibrator"],
            "pytorch_rmse": outputs["pytorch"]["rmse_norm"],
            "onnx_rmse": outputs["onnx"]["rmse_norm"],
            "full_pipeline_parity_passed": bool(float(np.max(raw_angle_diffs)) < 1e-4 and float(np.max(screen_xy_diffs)) < 1e-4),
        }
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Run P13-C deterministic PyTorch vs ONNX full-pipeline replay")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    rep = run_deterministic_replay()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
