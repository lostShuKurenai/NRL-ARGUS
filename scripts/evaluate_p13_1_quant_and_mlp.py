"""P13.1 Task 4/5/14 Evaluator: Personalized Ridge vs Small PyTorch MLP + Experimental INT8 Quantization Audit."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eye.base import EyeState
from src.eye.mediapipe_face_landmarker import MediaPipeFaceLandmarker
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.datasets import normalize_mpiigaze_vector
from src.gaze.gaze_net import angular_error_deg, load_gazenet_checkpoint
from src.gaze.personalized_dataset import (
    PersonalizedGazeSample,
    compress_encoder_embedding,
    evaluate_personalized_gaze_sessions,
)
from src.camera.base import CameraFrame, CameraStatus

OUT_PATH = Path("reports/P13_1_QUANT_AND_MLP_BENCHMARK.json")


def _build_personalized_synthetic_samples(n_grid: int, repeats: int, seed: int) -> List[PersonalizedGazeSample]:
    from src.gaze.personalized_dataset import build_randomized_target_schedule

    rng = np.random.default_rng(seed)
    sched = build_randomized_target_schedule(n_grid, repeats=repeats, include_validation=True, seed=seed)
    samples: List[PersonalizedGazeSample] = []
    t = 1.0
    for s_idx, (role, tname, tx, ty) in enumerate(sched):
        for k in range(3):
            t += 0.08
            gx = (tx - 0.5) * 0.60 + float(rng.normal(0.0, 0.008))
            gy = (ty - 0.5) * 0.42 + float(rng.normal(0.0, 0.006))
            hy = float(rng.normal(0.0, 0.03))
            hp = (ty - 0.5) * 0.10 + float(rng.normal(0.0, 0.01))
            # Synthetic deterministic proxy for 16D frozen DS-CNN features
            emb16 = [round(float(v), 5) for v in ([gx * 1.4, gy * 1.2, hy, hp] + rng.normal(0.0, 0.08, 12).tolist())]
            samples.append(
                PersonalizedGazeSample(
                    participant_id="synth_p001",
                    session_id=f"s_{(s_idx // max(1, len(sched)//2)) + 1:02d}",
                    split_role=role,
                    target_name=tname,
                    target_x=float(tx),
                    target_y=float(ty),
                    iris_rel_x=0.5 + gx * 0.3,
                    iris_rel_y=0.5 + gy * 0.25,
                    left_ear=0.29,
                    right_ear=0.29,
                    head_yaw_rad=hy,
                    head_pitch_rad=hp,
                    head_roll_rad=0.0,
                    backend="gazenet_ds_cnn_onnx",
                    backend_yaw_rad=gx,
                    backend_pitch_rad=gy,
                    timestamp_s=t,
                    checkpoint_sha256="synthetic",
                    ds_cnn_features=emb16,
                )
            )
    return samples


def _eval_quantization_experiment(mpii_zip: Optional[Path]) -> Dict[str, Any]:
    """Check ONNX INT8 package feasibility & benchmark PyTorch FP32 vs Dynamic INT8 on p04/p11 if provided."""
    onnx_pkg_available = False
    onnx_quant_status = "UNKNOWN"
    try:
        import onnx  # noqa: F401
        import onnxruntime.quantization  # noqa: F401

        onnx_pkg_available = True
        onnx_quant_status = "AVAILABLE_NOT_PROMOTED"
    except Exception as exc:
        onnx_quant_status = f"SKIPPED_MISSING_DEPENDENCY({exc})"

    pt_path = Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.pt")
    fp32_model, _ = load_gazenet_checkpoint(pt_path)
    fp32_model.eval()
    q_model = torch.ao.quantization.quantize_dynamic(fp32_model, {nn.Linear}, dtype=torch.qint8).eval()

    eng_onnx = GazeInferenceEngine(
        GazeInferenceConfig(backend="gazenet_ds_cnn_onnx", allow_geometric_fallback=False, cpu_threads=4)
    )
    onnx_ok = eng_onnx.initialize()

    # Random parity check + CPU latency
    le = torch.randn(1, 3, 64, 96)
    re = torch.randn(1, 3, 64, 96)
    fg = torch.randn(1, 8)
    with torch.no_grad():
        y_fp32 = fp32_model(le, re, fg)
        y_int8 = q_model(le, re, fg)
        t0 = time.perf_counter()
        for _ in range(40):
            _ = fp32_model(le, re, fg)
        pt_fp32_ms = ((time.perf_counter() - t0) * 1000.0) / 40.0
        t0 = time.perf_counter()
        for _ in range(40):
            _ = q_model(le, re, fg)
        pt_int8_ms = ((time.perf_counter() - t0) * 1000.0) / 40.0

    b_fp32, b_int8 = io.BytesIO(), io.BytesIO()
    torch.save(fp32_model.state_dict(), b_fp32)
    torch.save(q_model.state_dict(), b_int8)

    genuine_eval: Dict[str, Any] = {"status": "NO_MPII_ZIP_PROVIDED"}
    if mpii_zip is not None and mpii_zip.is_file():
        fl = MediaPipeFaceLandmarker()
        if fl.initialize():
            fp32_errs, int8_errs, pitch_fp32, pitch_int8 = [], [], [], []
            try:
                with zipfile.ZipFile(mpii_zip, "r") as zf:
                    names = set(zf.namelist())
                    for pid in ("p04", "p11"):
                        prefix = f"Data/{pid}" if f"Data/{pid}/{pid}.txt" in names else f"MPIIFaceGaze/{pid}"
                        ann_k = f"{prefix}/{pid}.txt"
                        if ann_k not in names:
                            continue
                        lines = [ln.strip() for ln in zf.read(ann_k).decode("utf-8", errors="ignore").splitlines() if ln.strip()]
                        step = max(1, len(lines) // 60)
                        taken = 0
                        for idx in range(0, len(lines), step):
                            if taken >= 60:
                                break
                            parts = lines[idx].split()
                            if len(parts) < 27:
                                continue
                            img_k = f"{prefix}/{parts[0].replace(chr(92), '/')}"
                            if img_k not in names:
                                continue
                            bgr = cv2.imdecode(np.frombuffer(zf.read(img_k), dtype=np.uint8), cv2.IMREAD_COLOR)
                            if bgr is None:
                                continue
                            fc = np.array([float(parts[21]), float(parts[22]), float(parts[23])], dtype=np.float64)
                            gt = np.array([float(parts[24]), float(parts[25]), float(parts[26])], dtype=np.float64)
                            yaw_gt, pitch_gt = normalize_mpiigaze_vector(gt - fc)
                            f_res = fl.process_frame(CameraFrame(data=bgr, width=bgr.shape[1], height=bgr.shape[0], timestamp_s=float(len(fp32_errs) + 1) * 0.033, status=CameraStatus.OK))
                            prep = eng_onnx._prepare_gazenet_inputs(bgr, f_res, getattr(fl, "last_raw_landmarks", None))
                            if prep is None:
                                continue
                            le_np, re_np, fg_np = prep
                            with torch.no_grad():
                                p_fp = fp32_model(torch.from_numpy(le_np), torch.from_numpy(re_np), torch.from_numpy(fg_np))
                                p_q = q_model(torch.from_numpy(le_np), torch.from_numpy(re_np), torch.from_numpy(fg_np))
                            tgt = torch.tensor([[yaw_gt, pitch_gt]], dtype=torch.float32)
                            fp32_errs.append(float(angular_error_deg(p_fp, tgt)[0].item()))
                            int8_errs.append(float(angular_error_deg(p_q, tgt)[0].item()))
                            pitch_fp32.append(abs(math.degrees(float(p_fp[0, 1].item() - pitch_gt))))
                            pitch_int8.append(abs(math.degrees(float(p_q[0, 1].item() - pitch_gt))))
                            taken += 1
            finally:
                fl.close()
            if fp32_errs:
                fp_mean = float(np.mean(fp32_errs))
                q_mean = float(np.mean(int8_errs))
                delta = abs(q_mean - fp_mean)
                genuine_eval = {
                    "source": "MPIIFaceGaze_validation_p04_p11",
                    "samples": len(fp32_errs),
                    "fp32_mean_ang_deg": round(fp_mean, 4),
                    "pt_dynamic_int8_mean_ang_deg": round(q_mean, 4),
                    "mean_delta_deg": round(delta, 5),
                    "fp32_pitch_mae_deg": round(float(np.mean(pitch_fp32)), 4),
                    "pt_dynamic_int8_pitch_mae_deg": round(float(np.mean(pitch_int8)), 4),
                    "accuracy_gate_passed": bool(delta <= 0.35),
                }

    return {
        "onnx_int8_package_available": onnx_pkg_available,
        "onnx_int8_status": onnx_quant_status,
        "promoted_as_default": False,
        "onnx_fp32_baseline_ready": onnx_ok,
        "pytorch_dynamic_int8_benchmark": {
            "fp32_state_kb": round(len(b_fp32.getvalue()) / 1024.0, 2),
            "int8_state_kb": round(len(b_int8.getvalue()) / 1024.0, 2),
            "fp32_cpu_ms": round(pt_fp32_ms, 3),
            "int8_cpu_ms": round(pt_int8_ms, 3),
            "random_parity_deg": round(float(angular_error_deg(y_fp32, y_int8)[0].item()), 5),
            "genuine_p04_p11_eval": genuine_eval,
        },
    }


import math


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate P13.1 Ridge vs MLP & Experimental Quantization")
    parser.add_argument("--mpii-zip", type=str, default="", help="Optional MPIIFaceGaze.zip for offline p04/p11 quant eval")
    args = parser.parse_args(argv)

    mlp_vs_ridge: Dict[str, Any] = {}
    for grid_pts, repeats in ((9, 1), (16, 2), (25, 2)):
        s_list = _build_personalized_synthetic_samples(grid_pts, repeats, seed=grid_pts + 100)
        mlp_vs_ridge[f"grid_{grid_pts}_rep_{repeats}"] = {
            "7d_features": evaluate_personalized_gaze_sessions(s_list, feature_mode="7d"),
            "hybrid_ds_cnn": evaluate_personalized_gaze_sessions(s_list, feature_mode="hybrid_ds_cnn"),
        }

    quant_rep = _eval_quantization_experiment(Path(args.mpii_zip) if args.mpii_zip else None)
    report = {
        "report_id": "P13_1_QUANT_AND_MLP_BENCHMARK",
        "ridge_vs_mlp_synthetic_comparison": mlp_vs_ridge,
        "quantization_experiment": quant_rep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
