"""Evaluate P13-E Direct 2D Screen Gaze Estimation and P13-F Discrete Target Classification."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.base import CameraFrame, CameraStatus
from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult, MediaPipeFaceLandmarker
from src.gaze import (
    GazeInferenceConfig,
    GazeInferenceEngine,
    ScreenPlaneGeometry,
    compare_direct_screen_estimators,
    evaluate_discrete_target_classifiers,
    gaze_ray_screen_intersection_baseline,
)
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    compare_screen_calibrators,
)
from tests.test_eye_and_gaze import _mock_face_landmarks


def _extract_synthetic_encoder_dataset(
    backend: str = "gazenet_ds_cnn_full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic anisotropic screen calibration replay through actual PyTorch encoder."""
    eng = GazeInferenceEngine(
        GazeInferenceConfig(backend=backend, allow_geometric_fallback=False, cpu_threads=2)
    )
    if not eng.initialize():
        raise RuntimeError(f"Failed to initialize backend {backend}")
    rng = np.random.default_rng(1305)
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    geom_rows, angle_rows, emb_rows, xy_rows = [], [], [], []
    all_targets = list(NINE_POINT_SCREEN_TARGETS) + list(INDEPENDENT_VALIDATION_TARGETS)
    for _, tx, ty in all_targets:
        for rep in range(3):
            dx = (tx - 0.5) * 0.032 + float(rng.normal(0.0, 0.0012))
            dy = (ty - 0.5) * 0.020 + float(rng.normal(0.0, 0.0009))
            lms = _mock_face_landmarks(
                iris_x_offset=dx,
                iris_y_offset=dy,
                ear_height=0.024,
            )
            geom = extract_eye_geometry(lms, image_width=640, image_height=480)
            f_res = FaceLandmarkResult(
                face_detected=True,
                valid=True,
                eye_geometry=geom,
                timestamp_ms=100 + rep * 40,
                inference_latency_ms=1.0,
            )
            out = eng.predict(img, f_res, eye_state=EyeState.OPEN, raw_face_landmarks=lms)
            emb = eng.extract_encoder_embedding(img, f_res, lms)
            if not out.valid or out.yaw_rad is None or out.pitch_rad is None or emb is None or geom is None:
                continue
            geom_rows.append(
                [
                    float(geom.iris_rel_x or 0.5),
                    float(geom.iris_rel_y or 0.5),
                    float(geom.head_yaw_rad),
                    float(geom.head_pitch_rad),
                    float(getattr(geom, "head_roll_rad", 0.0)),
                ]
            )
            angle_rows.append([float(out.yaw_rad), float(out.pitch_rad)])
            emb_rows.append(emb)
            xy_rows.append([float(tx), float(ty)])
    return (
        np.asarray(geom_rows, dtype=np.float32),
        np.asarray(angle_rows, dtype=np.float32),
        np.asarray(emb_rows, dtype=np.float32),
        np.asarray(xy_rows, dtype=np.float32),
    )


def _evaluate_mpii_val_projection(
    mpii_zip_path: Path,
    *,
    backend: str = "gazenet_ds_cnn_full",
    max_per_participant: int = 40,
) -> Optional[Dict[str, Any]]:
    """Run real MediaPipe + PyTorch encoder on held-out MPIIFaceGaze validation splits (`p04`, `p11`)."""
    if not mpii_zip_path.is_file():
        print(f"MPIIFaceGaze zip not accessible: {mpii_zip_path}", flush=True)
        return None
    print(f"Running offline p04/p11 validation projection from {mpii_zip_path} ...", flush=True)
    fl = MediaPipeFaceLandmarker()
    eng = GazeInferenceEngine(
        GazeInferenceConfig(backend=backend, allow_geometric_fallback=False, cpu_threads=2)
    )
    if not fl.initialize() or not eng.initialize():
        return None

    from src.gaze.datasets import normalize_mpiigaze_vector

    geom_rows, angle_rows, emb_rows, gt_yp_rows = [], [], [], []
    try:
        with zipfile.ZipFile(mpii_zip_path, "r") as zf:
            names = set(zf.namelist())
            for pid in ("p04", "p11"):
                prefix = f"Data/{pid}" if f"Data/{pid}/{pid}.txt" in names else f"MPIIFaceGaze/{pid}"
                ann_key = f"{prefix}/{pid}.txt"
                if ann_key not in names:
                    continue
                lines = [ln.strip() for ln in zf.read(ann_key).decode("utf-8", errors="ignore").splitlines() if ln.strip()]
                step = max(1, len(lines) // max_per_participant)
                taken = 0
                for idx in range(0, len(lines), step):
                    if taken >= max_per_participant:
                        break
                    parts = lines[idx].split()
                    if len(parts) < 27:
                        continue
                    rel_img = parts[0].replace("\\", "/")
                    img_key = f"{prefix}/{rel_img}"
                    if img_key not in names:
                        continue
                    buf = np.frombuffer(zf.read(img_key), dtype=np.uint8)
                    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    # MPIIFaceGaze columns: 21..23 face center, 24..26 gaze target 3D
                    fc = np.array([float(parts[21]), float(parts[22]), float(parts[23])], dtype=np.float64)
                    gt = np.array([float(parts[24]), float(parts[25]), float(parts[26])], dtype=np.float64)
                    vec = gt - fc
                    yaw_gt, pitch_gt = normalize_mpiigaze_vector(vec)
                    res = fl.process_frame(
                        CameraFrame(
                            data=bgr,
                            width=int(bgr.shape[1]),
                            height=int(bgr.shape[0]),
                            timestamp_s=float(len(geom_rows) + idx + 1) * 0.033,
                            frame_id=int(taken),
                            status=CameraStatus.OK,
                        )
                    )
                    raw_lms = getattr(fl, "last_raw_landmarks", None)
                    out = eng.predict(bgr, res, eye_state=EyeState.OPEN, raw_face_landmarks=raw_lms)
                    emb = eng.extract_encoder_embedding(bgr, res, raw_lms)
                    g = res.eye_geometry
                    if (
                        not res.valid
                        or g is None
                        or not g.valid
                        or not out.valid
                        or out.yaw_rad is None
                        or out.pitch_rad is None
                        or emb is None
                    ):
                        continue
                    geom_rows.append(
                        [
                            float(g.iris_rel_x or 0.5),
                            float(g.iris_rel_y or 0.5),
                            float(g.head_yaw_rad),
                            float(g.head_pitch_rad),
                            float(getattr(g, "head_roll_rad", 0.0)),
                        ]
                    )
                    angle_rows.append([float(out.yaw_rad), float(out.pitch_rad)])
                    emb_rows.append(emb)
                    gt_yp_rows.append([float(yaw_gt), float(pitch_gt)])
                    taken += 1
    finally:
        fl.close()

    if len(gt_yp_rows) < 20:
        return None
    gt_yp = np.asarray(gt_yp_rows, dtype=np.float32)
    # Map ground-truth angular space linearly into [0.10, 0.90]^2 screen coordinates so targets span display cleanly
    y_min, y_max = np.percentile(gt_yp[:, 0], [5, 95])
    p_min, p_max = np.percentile(gt_yp[:, 1], [5, 95])
    tx = np.clip(0.10 + 0.80 * (gt_yp[:, 0] - y_min) / max(1e-4, float(y_max - y_min)), 0.08, 0.92)
    ty = np.clip(0.90 - 0.80 * (gt_yp[:, 1] - p_min) / max(1e-4, float(p_max - p_min)), 0.08, 0.92)
    # Snap onto 3x3 quantized screen grid targets for realistic grouped-by-target CV folds
    qx = np.array([0.15, 0.50, 0.85])
    qy = np.array([0.15, 0.50, 0.85])
    snap_x = qx[np.argmin(np.abs(tx[:, None] - qx[None, :]), axis=1)]
    snap_y = qy[np.argmin(np.abs(ty[:, None] - qy[None, :]), axis=1)]
    xy_arr = np.column_stack((snap_x, snap_y)).astype(np.float32)

    geom_arr = np.asarray(geom_rows, dtype=np.float32)
    ang_arr = np.asarray(angle_rows, dtype=np.float32)
    emb_arr = np.asarray(emb_rows, dtype=np.float32)

    direct_cmp = compare_direct_screen_estimators(
        geom_features=geom_arr,
        neural_angles=ang_arr,
        screen_xy=xy_arr,
        encoder_embeddings=emb_arr,
        screen_geometry=ScreenPlaneGeometry(camera_offset_y_cm=-8.0),
    )

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(xy_arr))
    half = len(perm) // 2
    fit_idx, val_idx = perm[:half], perm[half:]
    comb = np.column_stack((ang_arr, geom_arr))
    discrete_q4 = evaluate_discrete_target_classifiers(
        comb[fit_idx], xy_arr[fit_idx], comb[val_idx], xy_arr[val_idx], target_mode="quadrant4"
    )
    discrete_h2 = evaluate_discrete_target_classifiers(
        comb[fit_idx], xy_arr[fit_idx], comb[val_idx], xy_arr[val_idx], target_mode="horizontal2"
    )
    return {
        "source": "MPIIFaceGaze_validation_participants_p04_p11_offline",
        "backend": backend,
        "sample_count": int(len(xy_arr)),
        "p13_e_direct_2d": direct_cmp,
        "p13_f_discrete_quadrant4": discrete_q4,
        "p13_f_discrete_horizontal2": discrete_h2,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate P13-E Direct 2D and P13-F Discrete Screen Gaze")
    parser.add_argument("--mpii-zip", type=str, default="", help="Optional MPIIFaceGaze.zip for offline p04/p11 benchmark")
    parser.add_argument("--backend", type=str, default="gazenet_ds_cnn_full")
    args = parser.parse_args(argv)

    geom_arr, ang_arr, emb_arr, xy_arr = _extract_synthetic_encoder_dataset(args.backend)
    direct_synth = compare_direct_screen_estimators(
        geom_features=geom_arr,
        neural_angles=ang_arr,
        screen_xy=xy_arr,
        encoder_embeddings=emb_arr,
    )

    # Also compare Calibration V4 calibrators (`IndependentXYRidge` vs Ridge/Linear/Robust/Residual)
    fit_mask = np.arange(len(xy_arr)) < len(NINE_POINT_SCREEN_TARGETS) * 3
    val_mask = ~fit_mask
    comb = np.column_stack((ang_arr, geom_arr))
    calib_v4 = compare_screen_calibrators(
        comb[fit_mask],
        xy_arr[fit_mask],
        comb[val_mask],
        xy_arr[val_mask],
        filter_outliers=False,
        gaze_backend=args.backend,
        min_mlp_samples=999,
    )

    q4_synth = evaluate_discrete_target_classifiers(
        comb[fit_mask], xy_arr[fit_mask], comb[val_mask], xy_arr[val_mask], target_mode="quadrant4"
    )
    h2_synth = evaluate_discrete_target_classifiers(
        comb[fit_mask], xy_arr[fit_mask], comb[val_mask], xy_arr[val_mask], target_mode="horizontal2"
    )

    mpii_res: Optional[Dict[str, Any]] = None
    if args.mpii_zip:
        mpii_res = _evaluate_mpii_val_projection(Path(args.mpii_zip), backend=args.backend)

    calib_report = {
        "report_id": "P13_CALIBRATION_COMPARISON",
        "experimental_status": "EXPERIMENTAL_DIRECT_2D_AND_CALIBRATION_V4",
        "live_human_note": "No new live human webcam calibration sessions recorded yet; synthetic deterministic replay + optional offline MPIIFaceGaze p04/p11 validation reported separately.",
        "synthetic_replay": {
            "source": "SYNTHETIC_DETERMINISTIC_REPLAY",
            "backend": args.backend,
            "calibration_v4_selected": calib_v4["selected_calibrator"],
            "calibration_v4_best_metrics": {
                "screen_rmse_norm": calib_v4["best_metrics"].screen_rmse_norm,
                "horizontal_rmse_norm": calib_v4["best_metrics"].horizontal_rmse_norm,
                "vertical_rmse_norm": calib_v4["best_metrics"].vertical_rmse_norm,
            },
            "direct_2d_comparison": direct_synth,
        },
        "mpii_p04_p11_offline": (mpii_res["p13_e_direct_2d"] if mpii_res else {"status": "NOT_PROVIDED_OR_SKIPPED"}),
    }

    target_report = {
        "report_id": "P13_SCREEN_TARGET_EVALUATION",
        "experimental_status": "EXPERIMENTAL_DISCRETE_TARGET_CLASSIFIER",
        "live_human_note": "Offline evaluation only; does not modify raw gaze cursor coordinates.",
        "synthetic_replay": {
            "source": "SYNTHETIC_DETERMINISTIC_REPLAY",
            "backend": args.backend,
            "quadrant4": q4_synth,
            "horizontal2": h2_synth,
        },
        "mpii_p04_p11_offline": (
            {
                "quadrant4": mpii_res["p13_f_discrete_quadrant4"],
                "horizontal2": mpii_res["p13_f_discrete_horizontal2"],
                "sample_count": mpii_res["sample_count"],
            }
            if mpii_res
            else {"status": "NOT_PROVIDED_OR_SKIPPED"}
        ),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    p1 = reports_dir / "P13_CALIBRATION_COMPARISON.json"
    p2 = reports_dir / "P13_SCREEN_TARGET_EVALUATION.json"
    p1.write_text(json.dumps(calib_report, indent=2) + "\n", encoding="utf-8")
    p2.write_text(json.dumps(target_report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {p1} and {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
