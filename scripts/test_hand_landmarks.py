"""Standalone P2.1 hand landmark extraction preview (DRY-RUN, STOP-only)."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Deque, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import (
    CameraFrame,
    OpenCVCamera,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    resize_preserving_aspect,
)
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hand import (
    DEFAULT_HAND_MODEL_PATH,
    HAND_CONNECTIONS,
    HandLandmarkerConfig,
    HandLandmarkResult,
    MediaPipeHandLandmarker,
)
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P2.1 Hand Landmark Diagnostic (DRY-RUN)"


def draw_hand_overlay(
    image,
    *,
    frame: CameraFrame,
    hand_result: HandLandmarkResult,
    camera_fps: float,
    overall_fps: float,
    command: WheelchairCommand,
    display_size: tuple[int, int] = (1200, 900),
):
    """Render 21 hand landmarks, connections, and crisp telemetry at display_size."""
    import cv2

    canvas = resize_preserving_aspect(image, display_size)
    disp_h, disp_w = canvas.shape[:2]

    if hand_result.valid and hand_result.hand_detected and hand_result.landmarks is not None:
        pts_px = []
        for x_norm, y_norm, _z in hand_result.landmarks:
            px = max(0, min(disp_w - 1, int(round(float(x_norm) * disp_w))))
            py = max(0, min(disp_h - 1, int(round(float(y_norm) * disp_h))))
            pts_px.append((px, py))

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(canvas, pts_px[start_idx], pts_px[end_idx], (0, 220, 120), 3, cv2.LINE_AA)

        for idx, (px, py) in enumerate(pts_px):
            color = (0, 165, 255) if idx == 0 else (255, 220, 0)
            radius = 7 if idx == 0 else 5
            cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)

    hand_status = "DETECTED" if hand_result.hand_detected else "NOT DETECTED"
    if hand_result.hand_detected and hand_result.handedness:
        score_txt = (
            f" ({hand_result.handedness_score:.2f})"
            if hand_result.handedness_score is not None
            else ""
        )
        handedness_txt = f"{hand_result.handedness}{score_txt}"
    else:
        handedness_txt = "N/A"

    header = [
        (f"Hand: {hand_status} | Handedness: {handedness_txt} | Frame: {frame.frame_id}", (235, 235, 235)),
        (f"Capture: {frame.width}x{frame.height} | Cam FPS: {camera_fps:.1f} | Overall FPS: {overall_fps:.1f} | Infer: {hand_result.inference_latency_ms:.2f} ms", (215, 235, 215)),
        (f"Actual Motor Command: {command.value} | Mode: DRY-RUN (NO MOTORS)", (0, 255, 255)),
    ]
    footer = [("Controls: [Q / ESC] Safe Exit | Unmirrored camera coordinates", (215, 215, 215))]

    return draw_hud_panels(
        canvas,
        header_lines=header,
        footer_lines=footer,
        badge_text="HAND: OK" if hand_result.hand_detected else "NO HAND",
        badge_color=(35, 145, 70) if hand_result.hand_detected else (90, 90, 90),
    )


def run_hand_landmark_preview(
    *,
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: float = 30.0,
    model_path: Path = DEFAULT_HAND_MODEL_PATH,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> int:
    """Run live hand landmark visualization while maintaining STOP-only dry-run safety."""
    import cv2

    camera = OpenCVCamera(
        camera_index=camera_index,
        width=width,
        height=height,
        target_fps=target_fps,
    )
    landmarker = MediaPipeHandLandmarker(
        HandLandmarkerConfig(
            model_path=model_path,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()
    loop_timestamps: Deque[float] = deque(maxlen=30)
    last_logged_state: Optional[tuple[str, str]] = None

    def emit_stop_only(packet, camera_ok: bool) -> WheelchairCommand:
        nonlocal last_logged_state
        vetted = controller.evaluate(packet, camera_ok=camera_ok, now_s=time.monotonic())
        if vetted.command != WheelchairCommand.STOP:
            vetted = controller.trigger_emergency_stop("p2_1_movement_blocked")
        state_key = (vetted.command.value, vetted.reason)
        if state_key != last_logged_state:
            driver.send_command(vetted)
            last_logged_state = state_key
        return vetted.command

    try:
        emit_stop_only(controller.last_packet, camera_ok=True)
        if not landmarker.initialize():
            cmd = emit_stop_only(None, camera_ok=False)
            print(
                f"[ERROR] HandLandmarker init failed: {landmarker.last_error} | Command={cmd.value}",
                file=sys.stderr,
            )
            return 1

        if not camera.open():
            cmd = emit_stop_only(None, camera_ok=False)
            print(
                f"[ERROR] Camera open failed: {camera.last_error} | Command={cmd.value}",
                file=sys.stderr,
            )
            return 1

        disp_size = create_resizable_window(WINDOW_TITLE, width, height)

        while True:
            frame = camera.read()
            now_s = time.monotonic()

            hand_res = landmarker.process_frame(frame)
            fused = fusion.fuse(
                MultimodalInput(frame=frame, hand=None, eye=None, gaze=None, timestamp_s=now_s),
                now_s=now_s,
            )
            cmd = emit_stop_only(fused, camera_ok=frame.is_valid)

            if not frame.is_valid:
                print(
                    f"[WARN] Camera disconnected/invalid ({frame.status.value}); Command={cmd.value}",
                    file=sys.stderr,
                )
                break

            loop_timestamps.append(time.monotonic())
            overall_fps = (
                (len(loop_timestamps) - 1) / (loop_timestamps[-1] - loop_timestamps[0])
                if len(loop_timestamps) >= 2 and loop_timestamps[-1] > loop_timestamps[0]
                else 0.0
            )

            display_img = draw_hand_overlay(
                frame.data,
                frame=frame,
                hand_result=hand_res,
                camera_fps=camera.measured_fps,
                overall_fps=overall_fps,
                command=cmd,
                display_size=disp_size,
            )
            cv2.imshow(WINDOW_TITLE, display_img)

            if is_exit_key(cv2.waitKey(1) & 0xFF):
                break

        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        controller.trigger_emergency_stop(f"unexpected_exception: {exc}")
        driver.send_command(controller.last_packet)
        print(f"[ERROR] Hand landmark preview failed safely with STOP: {exc}", file=sys.stderr)
        return 1
    finally:
        driver.close()
        landmarker.close()
        camera.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P2.1 hand landmark preview")
    parser.add_argument("--camera-index", type=int, default=0, help="Video device index")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested target FPS")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--min-det-conf", type=float, default=0.5)
    parser.add_argument("--min-pres-conf", type=float, default=0.5)
    parser.add_argument("--min-track-conf", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        run_hand_landmark_preview(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            target_fps=args.fps,
            model_path=args.model_path,
            min_detection_confidence=args.min_det_conf,
            min_presence_confidence=args.min_pres_conf,
            min_tracking_confidence=args.min_track_conf,
        )
    )
