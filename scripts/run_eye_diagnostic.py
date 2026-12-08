"""Standalone Eye Tracking Lab: multi-backend eye tracking, personalized calibration & 4-tile dwell testing.

Deliberately excludes the hand recognition pipeline for isolated eye-tracking evaluation.
"""

from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import sys
import time
from typing import Any, Deque, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import (
    CameraFrame,
    CameraQualityAssistant,
    CameraSource,
    OpenCVCamera,
    create_resizable_window,
    is_exit_key,
)
from src.camera.display import DisplayViewportTransform, draw_hud_panels, query_active_window_size
from src.eye import (
    DEFAULT_FACE_MODEL_PATH,
    EyeState,
    FaceLandmarkerConfig,
    MediaPipeFaceLandmarker,
    TimestampBlinkDetector,
)
from src.gaze import (
    CURRENT_GAZE_CALIBRATION_SCHEMA,
    DEFAULT_GAZE_CALIBRATION_PATH,
    SUPPORTED_GAZE_BACKENDS,
    GazeInferenceConfig,
    GazeInferenceEngine,
    assess_calibration_quality,
    extract_screen_feature_vector,
    is_current_canthal_calibration,
)
from src.gaze.calibration_registry import CalibrationRegistry, make_camera_signature
from src.gaze.personalized_dataset import check_sample_quality
from src.gaze.screen_calibration import (
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    FixationDetector,
    GazeCursorSmoother,
    IndependentXYRidgeCalibrator,
    compare_screen_calibrators,
    evaluate_four_quadrant_reliability,
    evaluate_horizontal_only_reliability,
    get_screen_calibration_targets,
    load_screen_calibration,
    rolling_cursor_jitter_px,
    save_screen_calibration,
    screen_calibration_path_for_backend,
    snap_to_four_quadrant_tile,
    validate_calibration_diversity,
)
from src.iot.patient_ui import (
    PatientCommunicationController,
    overlay_pip_preview,
    render_calibration_target_overlay,
    render_patient_communication_screen,
)
from src.runtime import configure_bounded_cpu_threads

WINDOW_TITLE = "NRL_ARGUS - Standalone Eye Tracking Lab (Hand Pipeline Disabled)"
BACKEND_CYCLE: Tuple[str, ...] = (
    "geometric",
    "gazenet_ds_cnn_full",
    "gazenet_ds_cnn_onnx",
    "gazenet_mobilenetv3_full",
    "gazenet_mobilenetv3_onnx",
    "gazenet_ds_cnn",
    "hybrid_gaze_v2",
)
FOUR_LAB_TILES: Tuple[Tuple[str, float, float, float, float], ...] = (
    ("Water", 0.04, 0.05, 0.48, 0.48),
    ("Meal", 0.52, 0.05, 0.96, 0.48),
    ("Washroom", 0.04, 0.52, 0.48, 0.95),
    ("Help", 0.52, 0.52, 0.96, 0.95),
)


def render_eye_diagnostic_canvas(
    frame_bgr: Optional[np.ndarray],
    *,
    width: int = 1200,
    height: int = 800,
    eye_geom: Optional[object] = None,
    eye_state_txt: str = "UNKNOWN",
    gaze_dir_txt: str = "UNKNOWN",
    active_backend: str = "geometric",
    fallback_active: bool = False,
    fallback_reason: Optional[str] = None,
    yaw_pitch_rad: Optional[Tuple[float, float]] = None,
    raw_screen_xy: Optional[Tuple[float, float]] = None,
    cursor_xy: Optional[Tuple[float, float]] = None,
    active_target_xy: Optional[Tuple[float, float]] = None,
    tracking_state: str = "TRACKING_LOST",
    tracking_conf: float = 0.0,
    jitter_px: float = 0.0,
    fixation_s: float = 0.0,
    infer_ms: float = 0.0,
    profile_schema: str = "unknown",
    profile_stale: bool = True,
    screen_cal_mode: str = "UNCALIBRATED",
    screen_cal_rmse: Optional[float] = None,
    selection_allowed: bool = False,
    hovered_tile: Optional[str] = None,
    dwell_progress: float = 0.0,
    last_confirmed_tile: str = "None",
    cal_overlay: Optional[Tuple[str, Tuple[float, float], str]] = None,
    fps: float = 0.0,
    camera_quality_summary: str = "",
) -> np.ndarray:
    """Render live eye tracking lab view with landmarks, cursor pad, dwell & metrics."""
    canvas = np.full((height, width, 3), (14, 18, 26), dtype=np.uint8)

    pw = int(width * 0.43)
    ph = int(pw * 0.75)
    px0, py0 = 24, 72
    if frame_bgr is not None and frame_bgr.size > 0:
        cam_vis = frame_bgr.copy()
        if eye_geom is not None:
            for pts_arr, col, rad in (
                (getattr(eye_geom, "left_eye_px", None), (0, 230, 130), 2),
                (getattr(eye_geom, "right_eye_px", None), (0, 230, 130), 2),
                (getattr(eye_geom, "left_iris_px", None), (0, 165, 255), 3),
                (getattr(eye_geom, "right_iris_px", None), (0, 165, 255), 3),
            ):
                if pts_arr is not None:
                    for px, py in pts_arr:
                        cv2.circle(cam_vis, (int(round(px)), int(round(py))), rad, col, -1, cv2.LINE_AA)
        cam_res = cv2.resize(cam_vis, (pw, ph), interpolation=cv2.INTER_LINEAR)
        if py0 + ph < height - 50:
            canvas[py0 : py0 + ph, px0 : px0 + pw] = cam_res
            cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (0, 225, 255), 2)
    else:
        cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (45, 55, 70), -1)
        cv2.putText(canvas, "NO CAMERA SIGNAL", (px0 + 60, py0 + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 140, 255), 2)

    # Interactive 4-tile gaze cursor test pad on right
    vx1, vy1 = px0 + pw + 28, 72
    vw = width - vx1 - 24
    vh = int(vw * 0.56)
    cv2.rectangle(canvas, (vx1, vy1), (vx1 + vw, vy1 + vh), (22, 28, 38), -1)
    cv2.rectangle(canvas, (vx1, vy1), (vx1 + vw, vy1 + vh), (95, 130, 165), 2)

    for lbl, x1n, y1n, x2n, y2n in FOUR_LAB_TILES:
        tx1, ty1 = vx1 + int(round(x1n * vw)), vy1 + int(round(y1n * vh))
        tx2, ty2 = vx1 + int(round(x2n * vw)), vy1 + int(round(y2n * vh))
        is_hov = (lbl == hovered_tile)
        fill = (35, 82, 118) if is_hov else (30, 38, 52)
        bcol = (0, 255, 255) if is_hov else ((170, 60, 60) if lbl == "Help" else (85, 115, 145))
        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), fill, -1)
        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), bcol, 3 if is_hov else 2)
        cv2.putText(
            canvas,
            lbl,
            (tx1 + 18, (ty1 + ty2) // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (235, 245, 255),
            2,
            cv2.LINE_AA,
        )

    # Draw guided target crosshair if active
    if active_target_xy is not None:
        ax = vx1 + int(round(active_target_xy[0] * vw))
        ay = vy1 + int(round(active_target_xy[1] * vh))
        cv2.circle(canvas, (ax, ay), 16, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (ax, ay), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

    # Raw calibrated cursor (small magenta dot) + Smoothed cursor (cyan ring + dwell arc)
    if raw_screen_xy is not None:
        rxp = vx1 + int(round(max(0.0, min(1.0, raw_screen_xy[0])) * vw))
        ryp = vy1 + int(round(max(0.0, min(1.0, raw_screen_xy[1])) * vh))
        cv2.circle(canvas, (rxp, ryp), 5, (255, 80, 220), -1, cv2.LINE_AA)
    if cursor_xy is not None:
        cx_px = vx1 + int(round(max(0.0, min(1.0, cursor_xy[0])) * vw))
        cy_px = vy1 + int(round(max(0.0, min(1.0, cursor_xy[1])) * vh))
        col_c = (0, 255, 255) if tracking_state == "ACTIVE" else (0, 165, 255)
        cv2.circle(canvas, (cx_px, cy_px), 13, col_c, 3, cv2.LINE_AA)
        cv2.circle(canvas, (cx_px, cy_px), 4, (0, 255, 180), -1, cv2.LINE_AA)
        if dwell_progress > 0.0:
            cv2.ellipse(
                canvas,
                (cx_px, cy_px),
                (19, 19),
                -90,
                0,
                int(round(360.0 * min(1.0, dwell_progress))),
                (0, 220, 255),
                3,
                cv2.LINE_AA,
            )

    # Telemetry rows below camera & cursor pad
    ty = max(py0 + ph, vy1 + vh) + 28
    iris_x = getattr(eye_geom, "iris_rel_x", None) if eye_geom else None
    iris_y = getattr(eye_geom, "iris_rel_y", None) if eye_geom else None
    hy = math.degrees(float(getattr(eye_geom, "head_yaw_rad", 0.0))) if eye_geom else 0.0
    hp = math.degrees(float(getattr(eye_geom, "head_pitch_rad", 0.0))) if eye_geom else 0.0
    hr = math.degrees(float(getattr(eye_geom, "head_roll_rad", 0.0))) if eye_geom else 0.0
    raw_ear = getattr(eye_geom, "mean_ear", None) if eye_geom else None
    ear_v = float(raw_ear) if raw_ear is not None else 0.0
    iris_str = f"({iris_x:.4f}, {iris_y:.4f})" if (iris_x is not None and iris_y is not None) else "N/A"
    yp_str = f"({yaw_pitch_rad[0]:.4f}, {yaw_pitch_rad[1]:.4f})" if yaw_pitch_rad is not None else "N/A"
    raw_xy_str = f"({raw_screen_xy[0]:.3f}, {raw_screen_xy[1]:.3f})" if raw_screen_xy is not None else "N/A"
    cur_str = f"({cursor_xy[0]:.3f}, {cursor_xy[1]:.3f})" if cursor_xy is not None else "N/A"
    rmse_str = f"{screen_cal_rmse:.4f}" if screen_cal_rmse is not None else "N/A"

    fb_note = f" | FALLBACK: {fallback_reason}" if (fallback_active and fallback_reason) else ""
    left_rows = [
        f"Backend: {active_backend} (fallback={fallback_active}{fb_note}) | Infer={infer_ms:.2f}ms | FPS={fps:.1f}",
        f"Iris Canthal v3: {iris_str} | EAR={ear_v:.3f} ({eye_state_txt}) | TrackConf={tracking_conf:.2f}",
        f"Head Pose (deg): yaw={hy:+.1f} pitch={hp:+.1f} roll={hr:+.1f} | Dir={gaze_dir_txt}",
        f"Raw Angles (rad): {yp_str} | Raw Cal XY: {raw_xy_str}",
        f"Smoothed Cursor: {cur_str} | Jitter(30f)={jitter_px:.1f}px | Fixation={fixation_s:.2f}s | {tracking_state}",
        f"Profile Schema: {profile_schema} (stale={profile_stale}) | ScreenCal: {screen_cal_mode} (RMSE={rmse_str})",
        f"Gaze Request Gate: {'ALLOWED' if selection_allowed else 'BLOCKED (CALIBRATE [C])'} | Confirmed Tile: {last_confirmed_tile} | Motor=STOP",
    ]
    if camera_quality_summary:
        left_rows.append(f"Cam Assist: {camera_quality_summary}")
    for rtxt in left_rows:
        if ty < height - 46:
            cv2.putText(canvas, rtxt, (24, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 238, 250), 1, cv2.LINE_AA)
            ty += 24

    if cal_overlay is not None:
        t_lbl, (tx_n, ty_n), st_msg = cal_overlay
        render_calibration_target_overlay(canvas, label=t_lbl, target_xy=(tx_n, ty_n), status_msg=st_msg)

    draw_hud_panels(
        canvas,
        header_lines=[
            (f"NRL_ARGUS Eye Tracking Lab | Backend={active_backend} | Cal={screen_cal_mode} | Motor=STOP", (0, 235, 255)),
        ],
        footer_lines=[
            ("Keys: [L] Layout (Focus4/Horiz2/Diag) | [C] Calib | [B] Backend | [V] Guided | [I] PiP | [R] Cancel | [Q/ESC] Exit", (215, 225, 235)),
        ],
        badge_text="EYE_LAB",
        badge_color=(35, 115, 165),
    )
    return canvas


def _load_backend_screen_cal(
    backend: str,
    *,
    checkpoint_sha256: Optional[str] = None,
    camera_signature: str = "640x480_MJPG",
    screen_geometry: str = "1200x800",
    user_id: str = "p001",
):
    reg = CalibrationRegistry()
    loaded = reg.load_profile(
        user_id=user_id,
        gaze_backend=backend,
        camera_signature=camera_signature,
        checkpoint_sha256=checkpoint_sha256,
        screen_geometry=screen_geometry,
    )
    if loaded is None:
        p = screen_calibration_path_for_backend(backend)
        loaded = load_screen_calibration(
            p,
            require_current_schema=True,
            expected_backend=backend,
            expected_checkpoint_sha256=checkpoint_sha256,
        )
    if loaded is None:
        return None, "CALIBRATION REQUIRED", None, False, CURRENT_GAZE_CALIBRATION_SCHEMA
    sch = str(loaded.get("schema_version", CURRENT_GAZE_CALIBRATION_SCHEMA))
    if loaded["recommended_mode"] == "CONTINUOUS_CURSOR":
        return loaded["calibrator"], "CONTINUOUS_CURSOR", loaded["validation_rmse_norm"], True, sch
    q_ok = bool(loaded["discrete_fallback_enabled"]) and float(loaded.get("quadrant_accuracy", 0.0)) >= 0.90
    if q_ok:
        return loaded["calibrator"], "DISCRETE_4_QUADRANT", loaded["validation_rmse_norm"], True, sch
    if bool(loaded.get("horizontal_only_approved", False)):
        return loaded["calibrator"], "HORIZONTAL_ONLY", loaded["validation_rmse_norm"], True, sch
    return loaded["calibrator"], "DIAGNOSTIC_ONLY", loaded["validation_rmse_norm"], False, sch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NRL_ARGUS standalone Eye Tracking Lab")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--gaze-backend", choices=SUPPORTED_GAZE_BACKENDS, default="geometric")
    p.add_argument("--checkpoint", "--gazenet-checkpoint", dest="checkpoint", type=Path, default=None, help="Explicit PyTorch or ONNX gaze checkpoint path")
    p.add_argument("--allow-geometric-fallback", action="store_true")
    p.add_argument("--threads", type=int, default=4, help="Bounded CPU thread count for inference")
    p.add_argument("--layout", choices=("focus4", "horizontal2", "diagnostic"), default="focus4", help="Eye Lab view mode")
    p.add_argument("--fullscreen", action="store_true", help="Open Eye Lab fullscreen")
    p.add_argument("--theme", choices=("dark", "light", "high_contrast"), default="dark", help="Assist UI theme in Focus4/Horizontal2")
    p.add_argument("--pip", action="store_true", help="Show small webcam PiP in Focus4/Horizontal2 (off by default)")
    p.add_argument("--tts", action="store_true", help="Enable optional local TTS confirmation")
    p.add_argument("--horizontal-calib", action="store_true", help="Use horizontal-only calibration/validation targets")
    p.add_argument("--scan-seconds", type=float, default=4.5, help="Auto-scan interval (s) in horizontal2 mode")
    p.add_argument("--window-width", type=int, default=1200)
    p.add_argument("--window-height", type=int, default=800)
    p.add_argument("--calib-points", type=int, choices=(5, 9, 16, 25), default=9)
    p.add_argument("--dwell-seconds", type=float, default=1.5)
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--require-camera", action="store_true", help="Fail visibly when the live camera or face tracker is unavailable")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def run_eye_diagnostic(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    n_threads = max(1, int(getattr(args, "threads", 4)))
    configure_bounded_cpu_threads(n_threads)

    cam_ok = False
    if not args.no_camera:
        if camera is None:
            camera = OpenCVCamera(camera_index=args.camera_index, width=640, height=480, target_fps=30, buffer_size=1)
        cam_ok = camera.open()
        if not cam_ok:
            camera.release()
            camera = None

    face_lm = face_landmarker or MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH, num_faces=1))
    if cam_ok and not face_lm.is_initialized:
        face_lm.initialize()
    if getattr(args, "require_camera", False) and not (cam_ok and face_lm.is_initialized):
        print("[ERROR] Live camera or face tracker unavailable.", file=sys.stderr)
        if camera is not None:
            camera.release()
        return 1

    backend_idx = BACKEND_CYCLE.index(args.gaze_backend) if args.gaze_backend in BACKEND_CYCLE else 0

    allow_fb_init = bool(getattr(args, "allow_geometric_fallback", False)) or (args.gaze_backend == "geometric")

    def _init_engine(bname: str, ckpt: Optional[Path] = None, *, allow_fb: bool = False) -> GazeInferenceEngine:
        eng = GazeInferenceEngine(
            GazeInferenceConfig(
                backend=bname,
                checkpoint_path=ckpt,
                gaze_calibration_path=DEFAULT_GAZE_CALIBRATION_PATH,
                allow_geometric_fallback=allow_fb,
                cpu_threads=n_threads,
            )
        )
        ok = eng.initialize()
        if not ok:
            raise RuntimeError(f"Gaze backend {bname!r} unavailable: {eng.last_error} (refusing silent geometric switch)")
        return eng

    try:
        gaze_eng = _init_engine(args.gaze_backend, args.checkpoint, allow_fb=allow_fb_init)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if camera is not None:
            camera.release()
        if face_lm.is_initialized:
            face_lm.close()
        return 1
    prof_diag = assess_calibration_quality(gaze_eng.calibration_profile)
    prof_stale = (not is_current_canthal_calibration(gaze_eng.calibration_profile)) if gaze_eng.active_backend == "geometric" else False

    cam_sig = make_camera_signature(640, 480, "MJPG")
    disp_w = int(getattr(args, "window_width", 1200))
    disp_h = int(getattr(args, "window_height", 800))
    if not args.headless:
        disp_w, disp_h = create_resizable_window(WINDOW_TITLE, disp_w, disp_h)
        if bool(getattr(args, "fullscreen", False)):
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    scr_geom = f"{disp_w}x{disp_h}"
    cal_registry = CalibrationRegistry()
    active_cal, cal_mode, cal_rmse, selection_allowed, screen_cal_schema = _load_backend_screen_cal(
        gaze_eng.active_backend,
        checkpoint_sha256=gaze_eng.checkpoint_sha256,
        camera_signature=cam_sig,
        screen_geometry=scr_geom,
    )
    active_schema_txt = (
        screen_cal_schema
        if (active_cal is not None or gaze_eng.active_backend != "geometric")
        else f"uncalibrated (legacy_default={gaze_eng.calibration_profile.calibration_schema_version})"
    )
    print(
        f"[EYE LAB] cam_ok={cam_ok} backend={gaze_eng.active_backend} fallback={gaze_eng.fallback_active} "
        f"screen_schema={active_schema_txt} cal_mode={cal_mode} sel_ok={selection_allowed}"
    )
    if gaze_eng.fallback_active:
        print(f"[EYE LAB][WARNING] Explicit geometric fallback active -> {gaze_eng.last_error}")

    lab_layout = str(getattr(args, "layout", "diagnostic")).strip().lower()
    if lab_layout not in ("focus4", "horizontal2", "diagnostic"):
        lab_layout = "diagnostic"
    patient_ui = PatientCommunicationController(
        dwell_seconds=args.dwell_seconds,
        iot_store=None,
        enable_tts=bool(getattr(args, "tts", False)),
        simple_mode=True,
        theme=str(getattr(args, "theme", "dark")),
        layout_mode=lab_layout,
        horizontal_scan_interval_s=float(getattr(args, "scan_seconds", 4.5)),
        show_pip=bool(getattr(args, "pip", False)),
    )
    def _sync_ui_gate() -> None:
        if cal_mode == "HORIZONTAL_ONLY" and patient_ui.layout_mode == "horizontal2":
            patient_ui.set_gaze_selection_allowed(True)
        elif cal_mode == "HORIZONTAL_ONLY":
            patient_ui.set_gaze_selection_allowed(False, "Horizontal-only calibrated: switch to HORIZONTAL2 [L] or recalibrate [C]")
        elif selection_allowed:
            patient_ui.set_gaze_selection_allowed(True)
        else:
            patient_ui.set_gaze_selection_allowed(False, f"{cal_mode}: run calibration [C]")
        patient_ui.caregiver_feedback = f"Eye Lab {gaze_eng.active_backend} | Cal={cal_mode}" + (f" (RMSE={cal_rmse:.3f})" if cal_rmse is not None else "")

    _sync_ui_gate()

    blink_det = TimestampBlinkDetector()
    smoother = GazeCursorSmoother()
    fix_det = FixationDetector()
    cam_assist = CameraQualityAssistant()
    last_cam_q_txt = ""
    cursor_hist: Deque[Tuple[float, float]] = deque(maxlen=30)
    fps_win: Deque[float] = deque(maxlen=30)

    fit_grid = get_screen_calibration_targets(args.calib_points, randomize=True, seed=42)
    calibrating = False
    cal_horiz_mode = bool(getattr(args, "horizontal_calib", False))
    cal_stage = "FIT"
    cal_idx = 0
    cal_settle_until = 0.0
    cal_next_sample_t = 0.0
    cal_prev_vec = None
    cal_attempted = 0
    fit_feats: List[np.ndarray] = []
    fit_xy: List[Tuple[float, float]] = []
    val_feats: List[np.ndarray] = []
    val_xy: List[Tuple[float, float]] = []

    guided_test_targets: Tuple[Tuple[str, float, float], ...] = (
        ("Water", 0.26, 0.26),
        ("Meal", 0.74, 0.26),
        ("Washroom", 0.26, 0.74),
        ("Help", 0.74, 0.74),
    )
    guided_active = False
    guided_idx = 0

    hovered_tile: Optional[str] = None
    dwell_tile: Optional[str] = None
    dwell_elapsed = 0.0
    last_confirmed = "None"
    last_t = time.monotonic()
    step_idx = 0

    try:
        while args.max_frames is None or step_idx < args.max_frames:
            step_idx += 1
            now_s = time.monotonic()
            dt_s = max(0.005, min(now_s - last_t, 0.25))
            last_t = now_s
            frame: Optional[CameraFrame] = camera.read() if (camera is not None and cam_ok) else None

            eye_geom = None
            eye_state_txt = "NO_CAM"
            gaze_dir_txt = "UNKNOWN"
            yp: Optional[Tuple[float, float]] = None
            raw_xy: Optional[Tuple[float, float]] = None
            cursor_xy: Optional[Tuple[float, float]] = None
            track_state = "TRACKING_LOST"
            track_conf = 0.0
            infer_ms = 0.0
            fix_s = 0.0

            if frame is not None and frame.is_valid and face_lm.is_initialized:
                f_res = face_lm.process_frame(frame)
                cam_rep = cam_assist.assess(frame.data, f_res)
                last_cam_q_txt = (
                    f"Q={cam_rep.quality_score:.2f} Lum={cam_rep.brightness_mean:.0f} "
                    f"Sharp={cam_rep.sharpness_laplacian:.1f} Span={cam_rep.eye_span_px:.1f}px "
                    f"Dist={cam_rep.relative_viewing_distance} | {'; '.join(cam_rep.messages[:2])}"
                )
                eye_geom = f_res.eye_geometry
                track_conf = float(eye_geom.confidence) if eye_geom else 0.0
                eye_m = blink_det.update_from_face_result(f_res, now_s)
                eye_state_txt = eye_m.state.value
                g_out = gaze_eng.predict(
                    frame.data,
                    f_res,
                    eye_state=eye_m.state,
                    timestamp_s=now_s,
                    raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
                )
                infer_ms = float(g_out.inference_latency_ms)
                gaze_dir_txt = g_out.discrete_direction.value
                feat_vec = extract_screen_feature_vector(f_res, g_out, include_geom_with_neural=True)
                yp = (g_out.yaw_rad, g_out.pitch_rad) if (g_out.valid and g_out.yaw_rad is not None and g_out.pitch_rad is not None) else None

                if calibrating:
                    cur_list = (
                        (HORIZONTAL_FIT_TARGETS if cal_horiz_mode else fit_grid)
                        if cal_stage == "FIT"
                        else (HORIZONTAL_VAL_TARGETS if cal_horiz_mode else INDEPENDENT_VALIDATION_TARGETS)
                    )
                    if cal_idx >= len(cur_list):
                        if cal_stage == "FIT":
                            cal_stage = "VAL"
                            cal_idx = 0
                            cal_settle_until = now_s + 1.0
                            cal_next_sample_t = cal_settle_until
                        else:
                            fy = np.array(fit_feats, dtype=np.float32)
                            fxy = np.array(fit_xy, dtype=np.float32)
                            vy = np.array(val_feats, dtype=np.float32)
                            vxy = np.array(val_xy, dtype=np.float32)
                            exp_cnt = len(HORIZONTAL_FIT_TARGETS) if cal_horiz_mode else len(fit_grid)
                            div_ok, rx, ry, cov, div_reasons = validate_calibration_diversity(
                                fy, fxy, expected_targets_count=exp_cnt, horizontal_only=cal_horiz_mode
                            )
                            if len(fy) >= exp_cnt and div_ok:
                                cal_path = screen_calibration_path_for_backend(gaze_eng.active_backend)
                                if cal_horiz_mode:
                                    cal_obj = IndependentXYRidgeCalibrator().fit(fy, fxy)
                                    cal_obj.gaze_backend = gaze_eng.active_backend
                                    h_acc, h_rmse, h_ok = evaluate_horizontal_only_reliability(cal_obj, vy, vxy)
                                    active_cal = cal_obj
                                    cal_rmse = h_rmse
                                    if h_ok:
                                        cal_mode = "HORIZONTAL_ONLY"
                                        selection_allowed = True
                                        cal_registry.save_profile(
                                            active_cal,
                                            gaze_backend=gaze_eng.active_backend,
                                            camera_signature=cam_sig,
                                            checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                            screen_geometry=scr_geom,
                                            recommended_mode="HORIZONTAL_ONLY",
                                            validation_rmse_norm=h_rmse,
                                            validation_ang_deg=round(h_rmse * 25.0, 2),
                                            discrete_fallback_enabled=False,
                                            horizontal_only_approved=True,
                                            horizontal_accuracy=h_acc,
                                        )
                                        save_screen_calibration(
                                            cal_path,
                                            active_cal,
                                            recommended_mode="HORIZONTAL_ONLY",
                                            validation_rmse_norm=h_rmse,
                                            validation_ang_deg=round(h_rmse * 25.0, 2),
                                            discrete_fallback_enabled=False,
                                            gaze_backend=gaze_eng.active_backend,
                                            horizontal_only_approved=True,
                                            horizontal_accuracy=h_acc,
                                            display_size=(disp_w, disp_h),
                                            checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                        )
                                    else:
                                        cal_mode = "DIAGNOSTIC_ONLY"
                                        selection_allowed = False
                                    screen_cal_schema = CURRENT_GAZE_CALIBRATION_SCHEMA
                                    _sync_ui_gate()
                                    print(
                                        f"[EYE LAB] {gaze_eng.active_backend} -> independent_xy_ridge mode={cal_mode} "
                                        f"H-Acc={h_acc:.1%} H-RMSE={h_rmse:.4f} cov={cov:.0%} sel_ok={selection_allowed}"
                                    )
                                else:
                                    comp = compare_screen_calibrators(
                                        fy,
                                        fxy,
                                        vy,
                                        vxy,
                                        display_size=(disp_w, disp_h),
                                        gaze_backend=gaze_eng.active_backend,
                                    )
                                    sel = comp["selected_calibrator"]
                                    best_m = comp["best_metrics"]
                                    active_cal = comp["calibrator_object"]
                                    cal_rmse = best_m.screen_rmse_norm
                                    v4_sum = comp.get("calibration_v4_summary", {})
                                    h_acc, _, h_ok = evaluate_horizontal_only_reliability(active_cal, vy, vxy)
                                    if comp["recommended_mode"] == "CONTINUOUS_CURSOR":
                                        cal_mode = "CONTINUOUS_CURSOR"
                                        selection_allowed = True
                                        cal_registry.save_profile(
                                            active_cal,
                                            gaze_backend=gaze_eng.active_backend,
                                            camera_signature=cam_sig,
                                            checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                            screen_geometry=scr_geom,
                                            recommended_mode="CONTINUOUS_CURSOR",
                                            validation_rmse_norm=best_m.screen_rmse_norm,
                                            validation_ang_deg=best_m.estimated_angular_error_deg,
                                            discrete_fallback_enabled=False,
                                            horizontal_only_approved=h_ok,
                                            horizontal_accuracy=h_acc,
                                            calibration_v4_metrics=v4_sum,
                                        )
                                        save_screen_calibration(
                                            cal_path,
                                            active_cal,
                                            recommended_mode="CONTINUOUS_CURSOR",
                                            validation_rmse_norm=best_m.screen_rmse_norm,
                                            validation_ang_deg=best_m.estimated_angular_error_deg,
                                            discrete_fallback_enabled=False,
                                            gaze_backend=gaze_eng.active_backend,
                                            horizontal_only_approved=h_ok,
                                            horizontal_accuracy=h_acc,
                                            display_size=(disp_w, disp_h),
                                            checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                            calibration_v4_metrics=v4_sum,
                                        )
                                    else:
                                        mode_q, q_ok, q_acc = evaluate_four_quadrant_reliability(active_cal, vy, vxy)
                                        cal_mode = mode_q if q_ok else ("HORIZONTAL_ONLY" if h_ok else "DIAGNOSTIC_ONLY")
                                        selection_allowed = bool(q_ok or h_ok)
                                        if q_ok or h_ok:
                                            cal_registry.save_profile(
                                                active_cal,
                                                gaze_backend=gaze_eng.active_backend,
                                                camera_signature=cam_sig,
                                                checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                                screen_geometry=scr_geom,
                                                recommended_mode=cal_mode,
                                                validation_rmse_norm=best_m.screen_rmse_norm,
                                                validation_ang_deg=best_m.estimated_angular_error_deg,
                                                discrete_fallback_enabled=q_ok,
                                                quadrant_accuracy=q_acc,
                                                horizontal_only_approved=h_ok,
                                                horizontal_accuracy=h_acc,
                                                calibration_v4_metrics=v4_sum,
                                            )
                                            save_screen_calibration(
                                                cal_path,
                                                active_cal,
                                                recommended_mode=cal_mode,
                                                validation_rmse_norm=best_m.screen_rmse_norm,
                                                validation_ang_deg=best_m.estimated_angular_error_deg,
                                                discrete_fallback_enabled=q_ok,
                                                gaze_backend=gaze_eng.active_backend,
                                                quadrant_accuracy=q_acc,
                                                horizontal_only_approved=h_ok,
                                                horizontal_accuracy=h_acc,
                                                display_size=(disp_w, disp_h),
                                                checkpoint_sha256=gaze_eng.checkpoint_sha256,
                                                calibration_v4_metrics=v4_sum,
                                            )
                                    screen_cal_schema = CURRENT_GAZE_CALIBRATION_SCHEMA
                                    _sync_ui_gate()
                                    print(
                                        f"[EYE LAB] {gaze_eng.active_backend} -> {sel} mode={cal_mode} "
                                        f"RMSE={cal_rmse:.4f} (H={best_m.horizontal_rmse_norm:.4f} V={best_m.vertical_rmse_norm:.4f} cov={cov:.0%}) "
                                        f"sel_ok={selection_allowed}"
                                    )
                            else:
                                active_cal = None
                                cal_mode = "REJECTED_LOW_SPREAD"
                                selection_allowed = False
                                _sync_ui_gate()
                                print(f"[EYE LAB] Calibration rejected: {div_reasons}")
                            calibrating = False
                    elif now_s >= cal_settle_until and now_s >= cal_next_sample_t and feat_vec is not None:
                        cal_attempted += 1
                        q_ok_s, _, q_vec = check_sample_quality(
                            f_res.eye_geometry, eye_state=eye_m.state, prev_vec=cal_prev_vec, duplicate_eps=0.001
                        )
                        if q_ok_s:
                            cal_prev_vec = q_vec
                            cal_next_sample_t = now_s + 0.06
                            _, tx, ty = cur_list[cal_idx]
                            if cal_stage == "FIT":
                                fit_feats.append(feat_vec)
                                fit_xy.append((tx, ty))
                                if sum(1 for item in fit_xy if item == (tx, ty)) >= 8:
                                    cal_idx += 1
                                    cal_settle_until = now_s + 0.85
                                    cal_next_sample_t = cal_settle_until
                            else:
                                val_feats.append(feat_vec)
                                val_xy.append((tx, ty))
                                if sum(1 for item in val_xy if item == (tx, ty)) >= 6:
                                    cal_idx += 1
                                    cal_settle_until = now_s + 0.85
                                    cal_next_sample_t = cal_settle_until
                    track_state = "CALIBRATING"
                else:
                    if feat_vec is not None:
                        if active_cal is not None and len(feat_vec) == active_cal.input_dim:
                            p = active_cal.predict(feat_vec[None, ...])[0]
                            raw_xy = (float(p[0]), float(p[1]))
                            if cal_mode == "DISCRETE_4_QUADRANT":
                                _, raw_xy = snap_to_four_quadrant_tile(raw_xy)
                        elif yp is not None:
                            raw_xy = (
                                max(0.0, min(1.0, 0.5 + float(yp[0]) / 0.16)),
                                max(0.0, min(1.0, 0.5 - float(yp[1]) / 0.14)),
                            )
                    cursor_xy, track_state = smoother.update(
                        raw_xy,
                        face_detected=bool(f_res.face_detected),
                        eyes_open=(eye_m.state == EyeState.OPEN),
                        now_s=now_s,
                        confidence=track_conf,
                    )
                    fix_s = fix_det.update(cursor_xy, tracking_state=track_state, now_s=now_s)
                    if cursor_xy is not None:
                        cursor_hist.append(cursor_xy)

            # Hover / Dwell: shared PatientCommunicationController in focus4/horizontal2, 4-tile pad in diagnostic
            hovered_tile = None
            if patient_ui.layout_mode in ("focus4", "horizontal2"):
                patient_ui.step_cursor(
                    cursor_xy,
                    tracking_state=track_state,
                    dt_s=dt_s,
                    confidence=track_conf,
                )
                hovered_tile = patient_ui.hovered_label
                if patient_ui.active_request_type and patient_ui.active_request_type != "None":
                    last_confirmed = f"{patient_ui.active_request_type} @ {patient_ui.active_request_timestamp or time.strftime('%H:%M:%S')}"
            else:
                if cursor_xy is not None:
                    for lbl, x1n, y1n, x2n, y2n in FOUR_LAB_TILES:
                        if x1n <= cursor_xy[0] <= x2n and y1n <= cursor_xy[1] <= y2n:
                            hovered_tile = lbl
                            break
                if not selection_allowed or track_state == "TRACKING_LOST":
                    dwell_tile = None
                    dwell_elapsed = 0.0
                elif track_state == "ACTIVE" and hovered_tile is not None:
                    if dwell_tile != hovered_tile:
                        dwell_tile = hovered_tile
                        dwell_elapsed = 0.0
                    else:
                        dwell_elapsed += dt_s
                        if dwell_elapsed >= patient_ui.dwell_seconds:
                            last_confirmed = f"{hovered_tile} @ {time.strftime('%H:%M:%S')}"
                            if guided_active and hovered_tile == guided_test_targets[guided_idx][0]:
                                guided_idx = (guided_idx + 1) % len(guided_test_targets)
                            dwell_elapsed = 0.0
                elif track_state == "ACTIVE":
                    dwell_tile = None
                    dwell_elapsed = 0.0

            jitter_px = rolling_cursor_jitter_px(cursor_hist, (disp_w, disp_h))
            fps_win.append(time.monotonic())
            fps_val = (len(fps_win) - 1) / max(1e-3, fps_win[-1] - fps_win[0]) if len(fps_win) >= 2 else 0.0

            if not args.headless:
                cal_overlay = None
                if calibrating:
                    cur_list = (
                        (HORIZONTAL_FIT_TARGETS if cal_horiz_mode else fit_grid)
                        if cal_stage == "FIT"
                        else (HORIZONTAL_VAL_TARGETS if cal_horiz_mode else INDEPENDENT_VALIDATION_TARGETS)
                    )
                    if cal_idx < len(cur_list):
                        tn, tx, ty = cur_list[cal_idx]
                        target_samples = sum(1 for item in (fit_xy if cal_stage == "FIT" else val_xy) if item == (tx, ty))
                        need_samples = 8 if cal_stage == "FIT" else 6
                        cal_settling = time.monotonic() < cal_settle_until
                        cal_overlay = (
                            f"{cal_stage}: {tn}",
                            (tx, ty),
                            f"{'Settling gaze...' if cal_settling else f'Capturing {target_samples}/{need_samples}'} | Target {cal_idx + 1}/{len(cur_list)}",
                        )
                win_w, win_h = query_active_window_size(WINDOW_TITLE, disp_w, disp_h)
                xform = DisplayViewportTransform(disp_w, disp_h, win_w, win_h)
                if patient_ui.layout_mode in ("focus4", "horizontal2"):
                    canvas = render_patient_communication_screen(
                        patient_ui,
                        width=disp_w,
                        height=disp_h,
                        cursor_xy=cursor_xy,
                        raw_cursor_xy=raw_xy,
                        tracking_state=track_state,
                        input_mode="EYE_LAB",
                        eye_state_txt=eye_state_txt,
                        viewport_transform=xform,
                        camera_preview=(frame.data if frame is not None and frame.is_valid else None),
                        show_pip=(patient_ui.show_pip and cal_overlay is None),
                    )
                    if cal_overlay is not None:
                        t_lbl, (tx_n, ty_n), st_msg = cal_overlay
                        render_calibration_target_overlay(
                            canvas,
                            label=t_lbl,
                            target_xy=(tx_n, ty_n),
                            status_msg=st_msg,
                            xform=xform,
                            progress_frac=(target_samples / float(need_samples)) if need_samples > 0 else 0.0,
                            settling=(time.monotonic() < cal_settle_until),
                        )
                else:
                    target_xy = (guided_test_targets[guided_idx][1], guided_test_targets[guided_idx][2]) if guided_active else None
                    canvas = render_eye_diagnostic_canvas(
                        frame.data if frame is not None else None,
                        width=disp_w,
                        height=disp_h,
                        eye_geom=eye_geom,
                        eye_state_txt=eye_state_txt,
                        gaze_dir_txt=gaze_dir_txt,
                        active_backend=gaze_eng.active_backend,
                        fallback_active=gaze_eng.fallback_active,
                        fallback_reason=gaze_eng.last_error if gaze_eng.fallback_active else None,
                        yaw_pitch_rad=yp,
                        raw_screen_xy=raw_xy,
                        cursor_xy=cursor_xy,
                        active_target_xy=target_xy,
                        tracking_state=track_state,
                        tracking_conf=track_conf,
                        jitter_px=jitter_px,
                        fixation_s=fix_s,
                        infer_ms=infer_ms,
                        profile_schema=screen_cal_schema,
                        profile_stale=(prof_stale if active_cal is None and gaze_eng.active_backend == "geometric" else False),
                        screen_cal_mode=cal_mode,
                        screen_cal_rmse=cal_rmse,
                        selection_allowed=selection_allowed,
                        hovered_tile=hovered_tile,
                        dwell_progress=(dwell_elapsed / patient_ui.dwell_seconds) if patient_ui.dwell_seconds > 0 else 0.0,
                        last_confirmed_tile=last_confirmed,
                        cal_overlay=cal_overlay,
                        fps=fps_val,
                        camera_quality_summary=last_cam_q_txt,
                    )
                cv2.imshow(WINDOW_TITLE, canvas)
                key = cv2.waitKey(1)
                k_low = key & 0xFF
                if is_exit_key(key):
                    if calibrating and k_low == 27:
                        calibrating = False
                    elif patient_ui.pending_confirmation is not None and k_low == 27:
                        patient_ui.cancel_pending()
                    else:
                        break
                if k_low == ord("c") and cam_ok:
                    cal_horiz_mode = bool(getattr(args, "horizontal_calib", False) or patient_ui.layout_mode == "horizontal2")
                    fit_grid = get_screen_calibration_targets(args.calib_points, randomize=True)
                    calibrating = True
                    cal_stage = "FIT"
                    cal_idx = 0
                    cal_settle_until = time.monotonic() + 1.0
                    cal_next_sample_t = cal_settle_until
                    cal_prev_vec = None
                    cal_attempted = 0
                    fit_feats.clear(); fit_xy.clear(); val_feats.clear(); val_xy.clear()
                    smoother.reset()
                    fix_det.reset()
                    dwell_tile = None
                    dwell_elapsed = 0.0
                elif k_low == ord("l"):
                    lab_order = ("focus4", "horizontal2", "diagnostic")
                    nxt_l = lab_order[(lab_order.index(patient_ui.layout_mode) + 1) % len(lab_order)] if patient_ui.layout_mode in lab_order else "focus4"
                    patient_ui.set_layout_mode(nxt_l)
                    _sync_ui_gate()
                elif k_low == ord("t"):
                    th = patient_ui.toggle_theme()
                    patient_ui.caregiver_feedback = f"Theme -> {th}"
                elif k_low == ord("i"):
                    pip_on = patient_ui.toggle_pip()
                    patient_ui.caregiver_feedback = f"Webcam PiP -> {'ON' if pip_on else 'OFF'}"
                elif k_low == ord("["):
                    dw = patient_ui.adjust_dwell(-0.2)
                    patient_ui.caregiver_feedback = f"Dwell duration -> {dw:.1f}s"
                elif k_low == ord("]"):
                    dw = patient_ui.adjust_dwell(0.2)
                    patient_ui.caregiver_feedback = f"Dwell duration -> {dw:.1f}s"
                elif k_low == ord("n") and patient_ui.layout_mode == "horizontal2":
                    patient_ui.next_horizontal_page()
                elif k_low == ord("p") and patient_ui.layout_mode == "horizontal2":
                    patient_ui.toggle_auto_scan()
                elif k_low == ord("b"):
                    backend_idx = (backend_idx + 1) % len(BACKEND_CYCLE)
                    nxt_b = BACKEND_CYCLE[backend_idx]
                    gaze_eng = _init_engine(nxt_b, allow_fb=True)
                    prof_diag = assess_calibration_quality(gaze_eng.calibration_profile)
                    prof_stale = (not is_current_canthal_calibration(gaze_eng.calibration_profile)) if gaze_eng.active_backend == "geometric" else False
                    active_cal, cal_mode, cal_rmse, selection_allowed, screen_cal_schema = _load_backend_screen_cal(
                        gaze_eng.active_backend,
                        checkpoint_sha256=gaze_eng.checkpoint_sha256,
                        camera_signature=cam_sig,
                        screen_geometry=scr_geom,
                    )
                    _sync_ui_gate()
                    smoother.reset()
                    fix_det.reset()
                    cursor_hist.clear()
                    print(f"[EYE LAB] Switched -> requested={nxt_b} active={gaze_eng.active_backend} fallback={gaze_eng.fallback_active}")
                elif k_low == ord("v"):
                    guided_active = not guided_active
                    guided_idx = 0
                elif k_low == ord("r"):
                    dwell_tile = None
                    dwell_elapsed = 0.0
                    last_confirmed = "Cancelled"
                    patient_ui.cancel_pending()
                elif ord("1") <= k_low <= ord("4") and patient_ui.layout_mode in ("focus4", "horizontal2"):
                    b_idx = k_low - ord("1")
                    if b_idx < len(patient_ui.buttons):
                        patient_ui.trigger_button(patient_ui.buttons[b_idx].label)
                elif k_low in (10, 13) and patient_ui.pending_confirmation is not None:
                    patient_ui.trigger_button(patient_ui.pending_confirmation)
            else:
                time.sleep(0.01)
    finally:
        if camera is not None:
            camera.release()
        if face_lm.is_initialized:
            face_lm.close()
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0


def main() -> int:
    return run_eye_diagnostic(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
