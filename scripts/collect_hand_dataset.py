"""Interactive P2.3 genuine hand landmark collector (5 Hz, unmirrored, STOP-only)."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import (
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
    MediaPipeHandLandmarker,
)
from src.hand.dataset import (
    DEFAULT_RAW_DATA_DIR,
    TRAINABLE_GESTURE_CLASSES,
    HandSampleRecord,
    compute_landmark_hash,
    load_raw_sessions,
)
from src.hand.geometry_features import SCHEMA_V1_63D
from src.hardware import DryRunMotorDriver

WINDOW_TITLE = "NRL_ARGUS - P2.3 Hand Landmark Collector (DRY-RUN)"

CLASS_INSTRUCTIONS: Dict[str, str] = {
    "open_palm": "Hold OPEN PALM (5 fingers extended; vary distance & slight tilt)",
    "closed_fist": "Hold CLOSED FIST (all fingers curled; vary slight orientation)",
    "point_up": "POINT UP (index finger up; repeat pose across tilts/distances)",
    "point_left": "POINT to YOUR physical LEFT (raw image +x; NOT screen left)",
    "point_right": "POINT to YOUR physical RIGHT (raw image -x; NOT screen right)",
    "point_down": "POINT DOWN (index finger down; simulation-only class)",
    "other_hand": "OTHER_HAND: diverse casual poses, resting hands & transitions",
}


def resolve_session_paths(
    raw_root: Path,
    participant_id: str,
    session_id: str,
    *,
    resume: bool,
    overwrite: bool,
) -> Tuple[Path, Path, Path, int]:
    """Detect existing sessions and prevent accidental overwrites."""
    session_dir = raw_root / participant_id / session_id
    meta_path = session_dir / "session_meta.json"
    jsonl_path = session_dir / "samples.jsonl"

    if jsonl_path.exists():
        if overwrite and resume:
            raise ValueError("Cannot pass both --overwrite and --resume")
        if not resume and not overwrite:
            raise FileExistsError(
                f"Existing session detected at {session_dir}. "
                "Use --resume to append or --overwrite to replace."
            )
        if overwrite:
            jsonl_path.unlink()
            if meta_path.exists():
                meta_path.unlink()
            return session_dir, meta_path, jsonl_path, 0
        existing_lines = [
            ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        return session_dir, meta_path, jsonl_path, len(existing_lines)

    return session_dir, meta_path, jsonl_path, 0


def build_remaining_collection_plan(
    session_counts: Counter,
    session_hand_counts: Counter,
    target_per_hand: int,
) -> List[Tuple[str, str, int]]:
    """Build remaining (label, hand_side, already_collected_for_step) steps for resume."""
    plan: List[Tuple[str, str, int]] = []
    target_per_class = target_per_hand * 2
    for label in TRAINABLE_GESTURE_CLASSES:
        if session_counts[label] >= target_per_class:
            continue
        for hand_side in ("RIGHT", "LEFT"):
            mp_side = "Right" if hand_side == "RIGHT" else "Left"
            have = min(target_per_hand, int(session_hand_counts[(label, mp_side)]))
            if have < target_per_hand:
                plan.append((label, hand_side, have))
    return plan


def _print_session_summary(
    participant_id: str,
    session_id: str,
    session_counts: Counter,
    target_per_class: int,
    raw_dir: Path,
) -> None:
    total = sum(session_counts.values())
    expected_total = target_per_class * len(TRAINABLE_GESTURE_CLASSES)
    complete = all(session_counts[c] >= target_per_class for c in TRAINABLE_GESTURE_CLASSES)
    _, diag = load_raw_sessions(raw_dir)
    n_sessions = diag["session_count"]

    print("\n=== NRL_ARGUS SESSION SUMMARY ===")
    print(f"Participant / Session : {participant_id} / {session_id}")
    print(f"Session Total         : {total} / {expected_total} ({'COMPLETE' if complete else 'INCOMPLETE'})")
    for label in TRAINABLE_GESTURE_CLASSES:
        print(f"  - {label:12s}: {session_counts[label]:3d} / {target_per_class}")
    print(f"Total Valid Sessions  : {n_sessions} (3 needed for pilot, 6 recommended)")
    if not complete:
        print(
            f"Resume command        : python scripts/collect_hand_dataset.py "
            f"--participant-id {participant_id} --session-id {session_id} --resume"
        )
    elif n_sessions < 3:
        next_num = n_sessions + 1
        print(
            f"Next session command  : python scripts/collect_hand_dataset.py "
            f"--participant-id {participant_id} --session-id {time.strftime('%Y%m%d')}_s{next_num:02d}"
        )
    else:
        print("Ready to prepare dataset: python scripts/prepare_hand_dataset.py")
    print(
        "Multi-participant note: Single-participant accuracy (e.g. p001 91%) is NOT cross-user generalization; "
        "collect separate participant IDs (--participant-id p002 --session-id <YYYYMMDD>_s01) for cross-user eval."
    )


def run_collection(args: argparse.Namespace) -> int:
    if getattr(args, "audit_only", False):
        recs, diag = load_raw_sessions(args.raw_dir)
        by_pid: Dict[str, Counter] = {}
        for r in recs:
            by_pid.setdefault(r.participant_id, Counter())[r.session_id] += 1
        summary = {
            "raw_dir": str(args.raw_dir),
            "total_records": len(recs),
            "participant_count": len(by_pid),
            "participants": {pid: dict(sess) for pid, sess in sorted(by_pid.items())},
            "cross_user_ready": len(by_pid) >= 2,
            "diagnostics": diag,
        }
        print(json.dumps(summary, indent=2))
        return 0

    import cv2

    try:
        session_dir, meta_path, jsonl_path, seq_start = resolve_session_paths(
            args.raw_dir,
            args.participant_id,
            args.session_id,
            resume=args.resume,
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    existing_records, _ = load_raw_sessions(args.raw_dir)
    session_counts: Counter = Counter(
        r.gesture_label for r in existing_records if r.session_id == args.session_id
    )
    session_hand_counts: Counter = Counter(
        (r.gesture_label, r.handedness)
        for r in existing_records
        if r.session_id == args.session_id
    )
    seen_hashes = {r.landmark_sha256 for r in existing_records}
    target_per_class = args.target_per_hand * 2
    expected_session_total = target_per_class * len(TRAINABLE_GESTURE_CLASSES)

    plan = build_remaining_collection_plan(
        session_counts,
        session_hand_counts,
        args.target_per_hand,
    )
    if not plan:
        print(f"[INFO] Session {args.participant_id}/{args.session_id} is already complete.")
        _print_session_summary(
            args.participant_id,
            args.session_id,
            session_counts,
            target_per_class,
            args.raw_dir,
        )
        manifest_path = Path(args.raw_dir) / "dataset_manifest.json"
        recs_all, diag_all = load_raw_sessions(args.raw_dir)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "vocabulary_version": getattr(args, "vocabulary_version", "v2_7class"),
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total_valid_samples": len(recs_all),
                    "diagnostics": diag_all,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    session_dir.mkdir(parents=True, exist_ok=True)
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {
                    "participant_id": args.participant_id,
                    "session_id": args.session_id,
                    "vocabulary_version": getattr(args, "vocabulary_version", "v2_7class"),
                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "camera_index": args.camera_index,
                    "camera_meta": getattr(args, "camera_meta", "webcam_640x480_unmirrored"),
                    "resolution": [args.width, args.height],
                    "camera_mirrored": False,
                    "lighting_condition": args.lighting,
                    "distance_band": args.distance,
                    "capture_hz": args.capture_hz,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    camera = OpenCVCamera(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
    )
    landmarker = MediaPipeHandLandmarker(
        HandLandmarkerConfig(model_path=args.model_path, num_hands=1)
    )
    fusion = SafetyFusionEngine(FusionConfig())
    controller = SafetyController(SafetyConfig())
    driver = DryRunMotorDriver()

    seq = seq_start
    plan_idx = 0
    paused = False
    countdown_until = time.monotonic() + args.countdown_s
    last_capture_s = 0.0
    capture_interval_s = 1.0 / max(args.capture_hz, 0.5)
    written_this_step = plan[0][2]
    session_written_lines: List[str] = (
        jsonl_path.read_text(encoding="utf-8").splitlines() if jsonl_path.exists() else []
    )
    session_complete = False

    try:
        driver.send_command(controller.last_packet)
        if not landmarker.initialize() or not camera.open():
            controller.evaluate(None, camera_ok=False, now_s=time.monotonic())
            driver.send_command(controller.last_packet)
            print("[ERROR] Camera or HandLandmarker failed to initialize.", file=sys.stderr)
            return 1

        disp_size = create_resizable_window(WINDOW_TITLE, args.width, args.height)
        disp_w, disp_h = disp_size

        while True:
            frame = camera.read()
            now_s = time.monotonic()

            fused = fusion.fuse(MultimodalInput(frame=frame, timestamp_s=now_s), now_s=now_s)
            vetted = controller.evaluate(fused, camera_ok=frame.is_valid, now_s=now_s)
            if vetted.command != WheelchairCommand.STOP:
                vetted = controller.trigger_emergency_stop("collection_stop_guard")
            if not frame.is_valid:
                driver.send_command(vetted)
                break

            hand_res = landmarker.process_frame(frame)
            canvas = resize_preserving_aspect(frame.data, disp_size)

            if hand_res.valid and hand_res.hand_detected and hand_res.landmarks is not None:
                pts = [
                    (
                        max(0, min(disp_w - 1, int(round(float(x) * disp_w)))),
                        max(0, min(disp_h - 1, int(round(float(y) * disp_h)))),
                    )
                    for x, y, _ in hand_res.landmarks
                ]
                for s_idx, e_idx in HAND_CONNECTIONS:
                    cv2.line(canvas, pts[s_idx], pts[e_idx], (0, 220, 120), 3, cv2.LINE_AA)
                for idx, (px, py) in enumerate(pts):
                    col = (0, 165, 255) if idx == 0 else (255, 220, 0)
                    cv2.circle(canvas, (px, py), 6 if idx == 0 else 4, col, -1, cv2.LINE_AA)

            if plan_idx < len(plan):
                label, expected_hand, _ = plan[plan_idx]
                in_countdown = now_s < countdown_until
                if paused:
                    badge_txt, badge_col = "PAUSED", (100, 100, 100)
                    rec_state = "PAUSED (not recording)"
                elif in_countdown:
                    rem = max(0.0, countdown_until - now_s)
                    badge_txt, badge_col = f"PREPARE {rem:.1f}s", (0, 140, 220)
                    rec_state = f"COUNTDOWN {rem:.1f}s (position hand)"
                else:
                    badge_txt, badge_col = "RECORDING 5Hz", (30, 30, 210)
                    rec_state = "ACTIVELY RECORDING (5 Hz)"

                if (
                    not paused
                    and not in_countdown
                    and (now_s - last_capture_s) >= capture_interval_s
                    and hand_res.valid
                    and hand_res.hand_detected
                    and hand_res.landmarks is not None
                    and hand_res.normalized_features is not None
                ):
                    lm_hash = compute_landmark_hash(hand_res.landmarks)
                    if lm_hash not in seen_hashes:
                        seen_hashes.add(lm_hash)
                        seq += 1
                        rec = HandSampleRecord(
                            sample_id=f"{args.session_id}_{seq:06d}",
                            gesture_label=label,
                            raw_landmarks=hand_res.landmarks,
                            normalized_features=hand_res.normalized_features,
                            feature_schema_version=SCHEMA_V1_63D,
                            participant_id=args.participant_id,
                            session_id=args.session_id,
                            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            timestamp_ms=hand_res.timestamp_ms,
                            handedness=hand_res.handedness or "Unknown",
                            handedness_score=hand_res.handedness_score,
                            image_width=frame.width,
                            image_height=frame.height,
                            camera_mirrored=False,
                            lighting_condition=args.lighting,
                            distance_band=args.distance,
                            landmark_sha256=lm_hash,
                        )
                        line = json.dumps(rec.to_dict())
                        with jsonl_path.open("a", encoding="utf-8") as f:
                            f.write(line + "\n")
                        session_written_lines.append(line)
                        session_counts[label] += 1
                        written_this_step += 1
                        last_capture_s = now_s

                        if written_this_step >= args.target_per_hand:
                            plan_idx += 1
                            if plan_idx < len(plan):
                                written_this_step = plan[plan_idx][2]
                                countdown_until = time.monotonic() + args.countdown_s
                            else:
                                session_complete = True
            else:
                session_complete = True
                label, expected_hand = "DONE", "N/A"
                badge_txt, badge_col = "SESSION COMPLETE", (35, 150, 60)
                rec_state = "SESSION COMPLETE - Press [Q/ESC] to finish"

            done_classes = sum(
                1 for c in TRAINABLE_GESTURE_CLASSES if session_counts[c] >= target_per_class
            )
            session_total = sum(session_counts.values())
            header = [
                (f"Participant: {args.participant_id} | Session: {args.session_id} | Status: {rec_state}", (240, 240, 240)),
                (
                    f"Class: {label.upper()} | Hand: {expected_hand} | Step: {min(plan_idx + 1, len(plan))}/{len(plan)}"
                    if not session_complete
                    else f"All {len(TRAINABLE_GESTURE_CLASSES)} classes reached target!",
                    (0, 255, 255),
                ),
                (
                    CLASS_INSTRUCTIONS.get(label, "Session complete. Review summary in terminal."),
                    (220, 240, 220),
                ),
                (
                    f"Step: {written_this_step}/{args.target_per_hand} | "
                    f"Class: {session_counts.get(label, 0)}/{target_per_class} | "
                    f"Session: {session_total}/{expected_session_total} ({done_classes}/7 classes done)",
                    (235, 235, 235),
                ),
            ]
            footer = [
                (
                    f"Detected Hand: {hand_res.handedness or 'None'} | "
                    f"Actual Motor Command: {vetted.command.value} (DRY-RUN)",
                    (0, 255, 255),
                ),
                ("Controls: [P/SPACE] Pause/Resume | [D/Backspace] Discard Last | [N] Next | [Q/ESC] Exit", (215, 215, 215)),
            ]
            draw_hud_panels(
                canvas,
                header_lines=header,
                footer_lines=footer,
                badge_text=badge_txt,
                badge_color=badge_col,
            )

            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(1) & 0xFF
            if is_exit_key(key):
                break
            elif key in (ord("p"), ord("P"), ord(" ")):
                paused = not paused
            elif key in (ord("n"), ord("N")) and not session_complete:
                plan_idx += 1
                if plan_idx < len(plan):
                    written_this_step = plan[plan_idx][2]
                    countdown_until = time.monotonic() + args.countdown_s
                else:
                    session_complete = True
            elif key in (ord("d"), ord("D"), 8):
                if session_written_lines:
                    removed = json.loads(session_written_lines.pop())
                    rem_label = removed.get("gesture_label", "")
                    if session_counts[rem_label] > 0:
                        session_counts[rem_label] -= 1
                    seen_hashes.discard(removed.get("landmark_sha256", ""))
                    jsonl_path.write_text(
                        ("\n".join(session_written_lines) + "\n") if session_written_lines else "",
                        encoding="utf-8",
                    )
                    if written_this_step > 0:
                        written_this_step -= 1

        return 0
    finally:
        driver.close()
        landmarker.close()
        camera.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        _print_session_summary(
            args.participant_id,
            args.session_id,
            session_counts,
            target_per_class,
            args.raw_dir,
        )
        manifest_path = Path(args.raw_dir) / "dataset_manifest.json"
        recs_all, diag_all = load_raw_sessions(args.raw_dir)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "vocabulary_version": getattr(args, "vocabulary_version", "v2_7class"),
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total_valid_samples": len(recs_all),
                    "diagnostics": diag_all,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS P2.3 genuine hand dataset collector")
    parser.add_argument("--participant-id", default="p001", help="Anonymous participant ID")
    parser.add_argument("--session-id", default=time.strftime("%Y%m%d_s01"), help="Unique session ID")
    parser.add_argument("--vocabulary-version", choices=("v2_7class", "p16_reach_exp"), default="v2_7class")
    parser.add_argument("--camera-meta", default="webcam_640x480_unmirrored", help="Camera hardware/placement tag")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--target-per-hand", type=int, default=50)
    parser.add_argument("--capture-hz", type=float, default=5.0)
    parser.add_argument("--countdown-s", type=float, default=3.0)
    parser.add_argument("--lighting", default="normal_indoor")
    parser.add_argument("--distance", default="mixed_near_med_far")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_HAND_MODEL_PATH)
    parser.add_argument("--resume", action="store_true", help="Resume an existing session")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing session")
    parser.add_argument("--audit-only", "--list-participants", dest="audit_only", action="store_true", help="Print participant/session dataset inventory and exit")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_collection(parse_args()))
