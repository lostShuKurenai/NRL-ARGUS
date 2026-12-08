"""Standalone P1 webcam diagnostic preview with strict STOP safety enforcement."""

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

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
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P1 Webcam Diagnostic (DRY-RUN)"


def draw_diagnostic_overlay(
    image,
    *,
    frame: CameraFrame,
    measured_fps: float,
    latency_ms: float,
    connection_status: str,
    command: WheelchairCommand,
    display_size: tuple[int, int] = (1200, 900),
    dry_run: bool = True,
    saved_notice: str = "",
):
    """Render scaled webcam preview and crisp diagnostic HUD."""
    canvas = resize_preserving_aspect(image, display_size)
    status_color = (80, 230, 120) if connection_status == "CONNECTED" else (0, 80, 255)
    header = [
        (f"Camera: {connection_status} | Frame: {frame.frame_id} | Res: {frame.width}x{frame.height}", status_color),
        (f"Measured FPS: {measured_fps:.1f} | Read+Loop Latency: {latency_ms:.2f} ms", (235, 235, 235)),
        (f"Actual Motor Command: {command.value} | Mode: {'DRY-RUN (NO MOTORS)' if dry_run else 'UNKNOWN'}", (0, 255, 255)),
    ]
    footer = [
        ("Controls: [Q / ESC] Safe Exit | [S] Save Snapshot (on press only)", (215, 215, 215)),
    ]
    if saved_notice:
        footer.append((saved_notice, (100, 255, 160)))

    return draw_hud_panels(
        canvas,
        header_lines=header,
        footer_lines=footer,
        badge_text="DRY-RUN: STOP",
        badge_color=(30, 120, 180),
    )


def run_diagnostic_preview(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: float = 30.0,
    snapshot_dir: Optional[Path] = None,
) -> int:
    """Run the P1 webcam diagnostic loop while holding the wheelchair in STOP."""
    import cv2

    save_dir = snapshot_dir or (PROJECT_ROOT / "data" / "raw")
    camera = OpenCVCamera(
        camera_index=camera_index,
        width=width,
        height=height,
        target_fps=target_fps,
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()
    last_logged_state: Optional[tuple[str, str]] = None
    saved_notice = ""
    saved_notice_until = 0.0

    def emit_safe(packet, camera_ok: bool) -> WheelchairCommand:
        nonlocal last_logged_state
        vetted = controller.evaluate(packet, camera_ok=camera_ok, now_s=time.monotonic())
        if vetted.command != WheelchairCommand.STOP:
            vetted = controller.trigger_emergency_stop("p1_movement_blocked")
        state_key = (vetted.command.value, vetted.reason)
        if state_key != last_logged_state:
            driver.send_command(vetted)
            last_logged_state = state_key
        return vetted.command

    try:
        emit_safe(controller.last_packet, camera_ok=True)
        if not camera.open():
            cmd = emit_safe(None, camera_ok=False)
            print(
                f"[ERROR] Could not open camera index {camera_index}: "
                f"{camera.last_error} | Command={cmd.value}",
                file=sys.stderr,
            )
            return 1

        disp_size = create_resizable_window(WINDOW_TITLE, width, height)

        while True:
            t_start = time.monotonic()
            frame = camera.read()
            now_s = time.monotonic()

            fused = fusion.fuse(MultimodalInput(frame=frame, timestamp_s=now_s), now_s=now_s)
            cmd = emit_safe(fused, camera_ok=frame.is_valid)
            latency_ms = (time.monotonic() - t_start) * 1000.0

            if not frame.is_valid:
                print(
                    f"[WARN] Camera read invalid/disconnected ({frame.status.value}); "
                    f"Command={cmd.value}",
                    file=sys.stderr,
                )
                break

            if saved_notice and now_s > saved_notice_until:
                saved_notice = ""

            display_frame = draw_diagnostic_overlay(
                frame.data,
                frame=frame,
                measured_fps=camera.measured_fps,
                latency_ms=latency_ms,
                connection_status="CONNECTED",
                command=cmd,
                display_size=disp_size,
                dry_run=True,
                saved_notice=saved_notice,
            )
            cv2.imshow(WINDOW_TITLE, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if is_exit_key(key):
                break
            if key in (ord("s"), ord("S")):
                save_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_path = save_dir / f"diagnostic_{stamp}_f{frame.frame_id}.png"
                if cv2.imwrite(str(out_path), frame.data):
                    saved_notice = f"Snapshot saved: {out_path.name}"
                    saved_notice_until = time.monotonic() + 2.5
                    print(f"[INFO] Diagnostic frame saved to {out_path}")

        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        controller.trigger_emergency_stop(f"unexpected_exception: {exc}")
        driver.send_command(controller.last_packet)
        print(f"[ERROR] Diagnostic preview failed safely with STOP: {exc}", file=sys.stderr)
        return 1
    finally:
        driver.close()
        camera.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P1 webcam diagnostic preview")
    parser.add_argument("--camera-index", type=int, default=0, help="Video device index")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested target FPS")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        run_diagnostic_preview(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            target_fps=args.fps,
        )
    )
