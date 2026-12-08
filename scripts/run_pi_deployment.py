"""Lightweight single-process deployment runner for Raspberry Pi 4B (DRY-RUN STOP)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Any, Deque, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import (
    CameraFrame,
    CameraSource,
    CameraStatus,
    OpenCVCamera,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    resize_preserving_aspect,
)
from src.eye import FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze import SUPPORTED_GAZE_BACKENDS
from src.hand import HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.iot.patient_ui import render_patient_communication_screen
from src.runtime import LatestFrameSlot, PiDeploymentConfig, PiLightweightRuntime
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH

WINDOW_TITLE = "NRL_ARGUS - Pi Lightweight Deployment (DRY-RUN STOP)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS lightweight Raspberry Pi deployment runner")
    parser.add_argument("--config", type=Path, default=DEFAULT_PI_CONFIG_PATH)
    parser.add_argument("--mode", choices=("multimodal_split", "hand_only", "communication_only"), default=None)
    parser.add_argument("--gaze-backend", choices=SUPPORTED_GAZE_BACKENDS, default=None)
    parser.add_argument("--gazenet-checkpoint", type=Path, default=None)
    parser.add_argument("--no-camera", action="store_true", help="Run with synthetic blank frames (diagnostic mode)")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV window rendering")
    parser.add_argument("--fullscreen", action="store_true", help="Launch display fullscreen")
    parser.add_argument("--dashboard", action="store_true", help="Start localhost caregiver dashboard in-process")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max loop iterations for testing")
    return parser.parse_args()


def _load_runtime_config(args: argparse.Namespace) -> PiDeploymentConfig:
    base = PiDeploymentConfig.from_json(args.config) if args.config.is_file() else PiDeploymentConfig()
    data = dict(base.__dict__)
    if args.mode is not None:
        data["deployment_mode"] = args.mode
    if args.gaze_backend is not None:
        data["gaze_backend"] = args.gaze_backend
    if args.gazenet_checkpoint is not None:
        data["gazenet_checkpoint_path"] = args.gazenet_checkpoint
    if args.dashboard:
        data["enable_dashboard_server"] = True
    return PiDeploymentConfig(**data)


def run_pi_deployment(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    hand_landmarker: Optional[Any] = None,
    face_landmarker: Optional[Any] = None,
) -> int:
    cfg = _load_runtime_config(args)

    if hand_landmarker is None and cfg.deployment_mode != "communication_only":
        hand_landmarker = MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=cfg.hand_landmarker_path))
    hand_classifier = (
        HandGestureClassifier(HandClassifierConfig(checkpoint_path=cfg.hand_model_path))
        if cfg.deployment_mode != "communication_only" and cfg.hand_model_path.is_file()
        else None
    )
    if face_landmarker is None and cfg.deployment_mode != "hand_only":
        face_landmarker = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=cfg.face_landmarker_path, num_faces=1))

    hand_ready = False
    if hand_landmarker is not None and hand_classifier is not None:
        hm_ok = hand_landmarker.is_initialized if hasattr(hand_landmarker, "is_initialized") and hand_landmarker.is_initialized else hand_landmarker.initialize()
        hand_ready = hm_ok and hand_classifier.initialize()

    if face_landmarker is not None and not (hasattr(face_landmarker, "is_initialized") and face_landmarker.is_initialized):
        face_landmarker.initialize()

    def infer_hand(frame: CameraFrame):
        assert hand_landmarker is not None and hand_classifier is not None
        lm = hand_landmarker.process_frame(frame)
        return hand_classifier.classify(
            lm,
            image_width=frame.width,
            image_height=frame.height,
            now_s=frame.timestamp_s,
        ).prediction

    def infer_face(frame: CameraFrame):
        assert face_landmarker is not None
        res = face_landmarker.process_frame(frame)
        raw_lms = getattr(face_landmarker, "last_raw_landmarks", None)
        return res, raw_lms

    runtime = PiLightweightRuntime(
        cfg,
        hand_infer_fn=infer_hand if hand_ready else None,
        face_infer_fn=infer_face if face_landmarker is not None and face_landmarker.is_initialized else None,
    )

    slot = None
    if not args.no_camera:
        if camera is None:
            camera = OpenCVCamera(
                camera_index=cfg.camera_index,
                width=cfg.camera_width,
                height=cfg.camera_height,
                target_fps=cfg.camera_target_fps,
                fourcc=cfg.camera_fourcc,
                buffer_size=cfg.camera_buffer_size,
            )
        if not camera.open():
            runtime.step(None, hand_model_available=hand_ready)
            runtime.close()
            if hand_landmarker is not None:
                hand_landmarker.close()
            if face_landmarker is not None:
                face_landmarker.close()
            print("[ERROR] Shared camera failed to open; enforced STOP.", file=sys.stderr)
            return 1
        if cfg.use_latest_frame_slot:
            slot = LatestFrameSlot(camera)
            slot.start()

    disp_size = (1200, 900)
    if not args.headless:
        disp_size = create_resizable_window(WINDOW_TITLE, 1200, 900)
        if args.fullscreen:
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    fps_win: Deque[float] = deque(maxlen=30)
    last_render_t = 0.0
    frame_idx = 0

    try:
        while args.max_frames is None or frame_idx < args.max_frames:
            frame_idx += 1
            now_s = time.monotonic()
            if args.no_camera:
                frame: Optional[CameraFrame] = CameraFrame(
                    data=np.zeros((cfg.camera_height, cfg.camera_width, 3), dtype=np.uint8),
                    width=cfg.camera_width,
                    height=cfg.camera_height,
                    timestamp_s=now_s,
                    frame_id=frame_idx,
                    status=CameraStatus.OK,
                )
            elif slot is not None:
                frame = slot.take_latest()
                if frame is None:
                    time.sleep(0.005)
                    continue
            else:
                assert camera is not None
                frame = camera.read()

            decision, metrics = runtime.step(frame, hand_model_available=hand_ready, now_s=now_s)
            fps_win.append(time.monotonic())

            if not args.headless and (now_s - last_render_t) >= (1.0 / cfg.ui_render_hz):
                last_render_t = now_s
                if cfg.deployment_mode == "communication_only":
                    canvas = render_patient_communication_screen(
                        runtime.patient_ui,
                        width=disp_size[0],
                        height=disp_size[1],
                        cursor_xy=runtime._cursor_xy,
                        tracking_state=metrics.cursor_state,
                    )
                else:
                    canvas = resize_preserving_aspect(frame.data, disp_size)
                    fps_val = (len(fps_win) - 1) / max(1e-3, fps_win[-1] - fps_win[0]) if len(fps_win) >= 2 else 0.0
                    draw_hud_panels(
                        canvas,
                        [
                            (f"Pi Runtime ({cfg.deployment_mode}) | Gaze: {metrics.gaze_backend_used} (fb={metrics.gaze_fallback_active})", (235, 235, 235)),
                            (f"Sim Mobility: {metrics.mobility_command.value} | State: {decision.state.value} | FPS: {fps_val:.1f}", (120, 240, 160)),
                            (f"Cursor: {metrics.cursor_state} | Req: {metrics.active_request or 'NONE'} | Step: {metrics.step_latency_ms:.1f} ms", (220, 235, 255)),
                        ],
                        [
                            (f"Physical Motor Output: {metrics.physical_motor_command.value} (DISABLED)", (0, 255, 255)),
                            ("Press [Q / ESC] for Safe Exit", (215, 215, 215)),
                        ],
                    )
                cv2.imshow(WINDOW_TITLE, canvas)
                if is_exit_key(cv2.waitKey(1)):
                    break
            elif args.no_camera:
                time.sleep(0.01)
    finally:
        if slot is not None:
            slot.stop()
        if camera is not None:
            camera.release()
        if hand_landmarker is not None:
            hand_landmarker.close()
        if face_landmarker is not None:
            face_landmarker.close()
        runtime.close()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main() -> int:
    return run_pi_deployment(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
