"""Guided personal gaze dataset collector & Linear Ridge vs Poly Ridge vs MLP evaluator.

Collects numerical eye+head features ONLY by default (zero raw eye/face images stored
unless explicit consent flag `--save-images-consent` is provided).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import CameraSource, OpenCVCamera, create_resizable_window, is_exit_key
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.gaze import (
    DEFAULT_GAZE_CALIBRATION_PATH,
    SUPPORTED_GAZE_BACKENDS,
    GazeInferenceConfig,
    GazeInferenceEngine,
)
from src.gaze.personalized_dataset import (
    DEFAULT_PERSONALIZED_GAZE_DIR,
    PersonalizedGazeSample,
    build_randomized_target_schedule,
    check_sample_quality,
    compress_encoder_embedding,
    evaluate_personalized_gaze_sessions,
    load_personalized_sessions,
    save_personalized_samples_jsonl,
)
from src.runtime import configure_bounded_cpu_threads

WINDOW_TITLE = "NRL_ARGUS - Personalized Gaze Data Collector (Numerical Features Only)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Guided personalized gaze dataset collector & evaluator")
    p.add_argument("--participant-id", default="p001")
    p.add_argument("--session-id", default=time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--grid-points", type=int, choices=(9, 16, 25), default=16)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--samples-per-target", type=int, default=20, help="Valid non-duplicate frames per presentation")
    p.add_argument("--gaze-backend", choices=SUPPORTED_GAZE_BACKENDS, default="geometric")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_PERSONALIZED_GAZE_DIR)
    p.add_argument("--report", type=Path, default=Path("reports/personalized_gaze_eval.json"))
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--evaluate-only", action="store_true", help="Evaluate previously collected sessions without camera")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def run_collect_personalized_gaze(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    configure_bounded_cpu_threads(4)

    if args.evaluate_only or args.no_camera:
        existing = load_personalized_sessions(args.out_dir, participant_id=args.participant_id)
        if existing:
            rep = {
                "7d_features": evaluate_personalized_gaze_sessions(existing, feature_mode="7d"),
                "2d_features": evaluate_personalized_gaze_sessions(existing, feature_mode="2d"),
                "hybrid_ds_cnn": evaluate_personalized_gaze_sessions(existing, feature_mode="hybrid_ds_cnn"),
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(rep, indent=2))
        else:
            print(json.dumps({"status": "no_existing_sessions", "out_dir": str(args.out_dir)}))
        return 0

    if camera is None:
        camera = OpenCVCamera(camera_index=args.camera_index, width=640, height=480, target_fps=30, buffer_size=1)
    if not camera.open():
        print("[ERROR] Webcam unavailable.", file=sys.stderr)
        return 1
    face_lm = face_landmarker or MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH, num_faces=1))
    if not face_lm.is_initialized and not face_lm.initialize():
        camera.release()
        print("[ERROR] FaceLandmarker unavailable.", file=sys.stderr)
        return 1

    gaze_eng = GazeInferenceEngine(
        GazeInferenceConfig(
            backend=args.gaze_backend,
            checkpoint_path=args.checkpoint,
            gaze_calibration_path=DEFAULT_GAZE_CALIBRATION_PATH,
            allow_geometric_fallback=True,
        )
    )
    gaze_eng.initialize()
    blink_det = TimestampBlinkDetector()

    schedule = build_randomized_target_schedule(
        args.grid_points, repeats=args.repeats, include_validation=True, seed=42
    )
    disp_w, disp_h = (1200, 900) if args.headless else create_resizable_window(WINDOW_TITLE, 1200, 900)

    samples: List[PersonalizedGazeSample] = []
    idx = 0
    cur_count = 0
    rejected_count = 0
    last_status = "Look at red dot and hold head steady"
    settle_until = time.monotonic() + 1.0
    prev_vec: Optional[Tuple[float, float, float, float]] = None
    last_accept_t = 0.0
    step_idx = 0

    try:
        while idx < len(schedule) and (args.max_frames is None or step_idx < args.max_frames):
            step_idx += 1
            now_s = time.monotonic()
            frame = camera.read()
            if not frame.is_valid:
                continue

            f_res = face_lm.process_frame(frame)
            eye_m = blink_det.update_from_face_result(f_res, now_s)
            g_out = gaze_eng.predict(
                frame.data,
                f_res,
                eye_state=eye_m.state,
                timestamp_s=now_s,
                raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
            )
            role, tname, tx, ty = schedule[idx]
            settling = now_s < settle_until

            if not settling and (now_s - last_accept_t) >= 0.06:
                raw_lm = getattr(face_lm, "last_raw_landmarks", None)
                ok_q, reason_q, new_prev = check_sample_quality(
                    f_res.eye_geometry,
                    eye_state=eye_m.state,
                    prev_vec=prev_vec,
                )
                if ok_q and g_out.valid and g_out.yaw_rad is not None and g_out.pitch_rad is not None:
                    geom = f_res.eye_geometry
                    assert geom is not None
                    compact_emb = compress_encoder_embedding(
                        gaze_eng.extract_encoder_embedding(frame.data, f_res, raw_lm), out_dim=16
                    )
                    samples.append(
                        PersonalizedGazeSample(
                            participant_id=args.participant_id,
                            session_id=args.session_id,
                            split_role=role,
                            target_name=tname,
                            target_x=float(tx),
                            target_y=float(ty),
                            iris_rel_x=float(geom.iris_rel_x),
                            iris_rel_y=float(geom.iris_rel_y),
                            left_ear=float(geom.left_ear or 0.0),
                            right_ear=float(geom.right_ear or 0.0),
                            head_yaw_rad=float(geom.head_yaw_rad),
                            head_pitch_rad=float(geom.head_pitch_rad),
                            head_roll_rad=float(getattr(geom, "head_roll_rad", 0.0)),
                            backend=gaze_eng.active_backend,
                            backend_yaw_rad=float(g_out.yaw_rad),
                            backend_pitch_rad=float(g_out.pitch_rad),
                            timestamp_s=now_s,
                            checkpoint_sha256=gaze_eng.checkpoint_sha256,
                            ds_cnn_features=compact_emb,
                        )
                    )
                    prev_vec = new_prev
                    last_accept_t = now_s
                    cur_count += 1
                    last_status = f"ACCEPTED ({cur_count}/{args.samples_per_target})"
                    if cur_count >= args.samples_per_target:
                        idx += 1
                        cur_count = 0
                        prev_vec = None
                        settle_until = now_s + 0.85
                else:
                    rejected_count += 1
                    last_status = f"FILTERED: {reason_q}"

            if not args.headless:
                canvas = np.full((disp_h, disp_w, 3), (14, 18, 26), dtype=np.uint8)
                px, py = int(round(tx * disp_w)), int(round(ty * disp_h))
                cv2.circle(canvas, (px, py), 26, (0, 180, 255) if settling else (0, 255, 180), 3, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"[{role.upper()}] {tname} ({idx + 1}/{len(schedule)}) | Collected={len(samples)} Filtered={rejected_count}",
                    (28, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (230, 242, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "SETTLING..." if settling else last_status,
                    (max(24, px - 120), min(disp_h - 30, py + 48)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 240, 255) if not settling else (100, 185, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_TITLE, canvas)
                if is_exit_key(cv2.waitKey(1)):
                    break
    finally:
        camera.release()
        face_lm.close()
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if samples:
        save_p = args.out_dir / args.participant_id / f"{args.session_id}.jsonl"
        save_personalized_samples_jsonl(save_p, samples)
        all_samples = load_personalized_sessions(args.out_dir, participant_id=args.participant_id)
        rep = {
            "saved_session_file": str(save_p),
            "session_accepted": len(samples),
            "session_filtered": rejected_count,
            "raw_images_saved": False,
            "7d_features": evaluate_personalized_gaze_sessions(all_samples, feature_mode="7d", display_size=(disp_w, disp_h)),
            "2d_features": evaluate_personalized_gaze_sessions(all_samples, feature_mode="2d", display_size=(disp_w, disp_h)),
            "hybrid_ds_cnn": evaluate_personalized_gaze_sessions(all_samples, feature_mode="hybrid_ds_cnn", display_size=(disp_w, disp_h)),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(samples)} numerical samples -> {save_p}")
        print(json.dumps(rep, indent=2))
    return 0


def main() -> int:
    return run_collect_personalized_gaze(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
