"""Unit and safety tests for Milestone P16 (Reach Hand Vocab, 0.5s Safety Filter, Head Research, Colab V4)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

from src.control.commands import WheelchairCommand
from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.eye.head_control_research import (
    EYE_CLOSURE_ARMING_ALLOWED,
    MOBILITY_INTEGRATION_ALLOWED,
    HeadControlCue,
    HeadControlResearchExtractor,
)
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.hand.base import HandGestureLabel
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hand.motion_v4 import ARGUSMotionV4Hybrid
from src.hand.reach_vocabulary import (
    ReachExperimentalGesture,
    ReachExperimentalTracker,
    classify_reach_experimental_geometry,
    load_reach_experimental_vocabulary,
)
from tests.test_eye_and_gaze import _mock_face_landmarks


def _make_hand_skeleton(pose: str) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.50, 0.70, 0.0]   # wrist
    pts[2] = [0.44, 0.62, 0.0]   # thumb mcp
    pts[5] = [0.45, 0.50, 0.0]   # index mcp
    pts[9] = [0.50, 0.48, 0.0]   # middle mcp
    pts[13] = [0.55, 0.50, 0.0]  # ring mcp
    pts[17] = [0.60, 0.53, 0.0]  # pinky mcp

    # Default curled fingertips near MCP
    pts[4] = [0.46, 0.58, 0.0]
    pts[6] = [0.46, 0.55, 0.0]
    pts[8] = [0.46, 0.59, 0.0]
    pts[10] = [0.50, 0.54, 0.0]
    pts[12] = [0.50, 0.58, 0.0]
    pts[14] = [0.55, 0.55, 0.0]
    pts[16] = [0.55, 0.59, 0.0]
    pts[18] = [0.60, 0.58, 0.0]
    pts[20] = [0.60, 0.61, 0.0]

    if pose == "index_up":
        pts[6] = [0.45, 0.40, 0.0]
        pts[8] = [0.45, 0.25, 0.0]
    elif pose == "v_sign":
        pts[6] = [0.44, 0.40, 0.0]
        pts[8] = [0.40, 0.25, 0.0]
        pts[10] = [0.52, 0.40, 0.0]
        pts[12] = [0.56, 0.25, 0.0]
    elif pose == "thumb_left":
        pts[4] = [0.62, 0.62, 0.0]
    elif pose == "thumb_right":
        pts[4] = [0.26, 0.62, 0.0]
    elif pose == "open_palm":
        pts[4] = [0.30, 0.55, 0.0]
        pts[6] = [0.45, 0.40, 0.0]; pts[8] = [0.45, 0.26, 0.0]
        pts[10] = [0.50, 0.38, 0.0]; pts[12] = [0.50, 0.24, 0.0]
        pts[14] = [0.55, 0.40, 0.0]; pts[16] = [0.55, 0.27, 0.0]
        pts[18] = [0.60, 0.43, 0.0]; pts[20] = [0.60, 0.31, 0.0]
    elif pose == "three_fingers":
        pts[6] = [0.45, 0.40, 0.0]; pts[8] = [0.45, 0.26, 0.0]
        pts[10] = [0.50, 0.38, 0.0]; pts[12] = [0.50, 0.24, 0.0]
        pts[14] = [0.55, 0.40, 0.0]; pts[16] = [0.55, 0.27, 0.0]
    return pts


class TestP16AIAndSafety(unittest.TestCase):
    def test_experimental_reach_vocabulary_and_unlock_guard(self) -> None:
        spec = load_reach_experimental_vocabulary()
        self.assertEqual(spec["schema_version"], "p16_reach_experimental_vocab_v1")
        self.assertFalse(spec["physical_motors_enabled"])

        tracker = ReachExperimentalTracker(unlock_hold_seconds=2.0)
        for pose, expected_g, expected_cmd in (
            ("index_up", ReachExperimentalGesture.INDEX_UP, WheelchairCommand.FORWARD),
            ("v_sign", ReachExperimentalGesture.V_SIGN, WheelchairCommand.BACKWARD),
            ("thumb_left", ReachExperimentalGesture.THUMB_LEFT, WheelchairCommand.LEFT),
            ("thumb_right", ReachExperimentalGesture.THUMB_RIGHT, WheelchairCommand.RIGHT),
            ("open_palm", ReachExperimentalGesture.OPEN_PALM, WheelchairCommand.STOP),
            ("closed_fist", ReachExperimentalGesture.CLOSED_FIST, WheelchairCommand.STOP),
        ):
            dec = tracker.step(_make_hand_skeleton(pose), now_s=1.0)
            self.assertEqual(dec.gesture, expected_g)
            self.assertEqual(dec.command, expected_cmd)

        # Mirrored camera thumb left flips cleanly back to THUMB_LEFT
        mir_thumb = _make_hand_skeleton("thumb_left").copy()
        mir_thumb[:, 0] = 1.0 - mir_thumb[:, 0]
        g_mir, _, _ = classify_reach_experimental_geometry(mir_thumb, camera_mirrored=True)
        self.assertEqual(g_mir, ReachExperimentalGesture.THUMB_LEFT)

        # Three-finger unlock requires 2.0s hold, outputs STOP, and NEVER bypasses E-STOP or safety lock
        pts3 = _make_hand_skeleton("three_fingers")
        self.assertFalse(tracker.step(pts3, now_s=10.0).unlock_requested)
        self.assertFalse(tracker.step(pts3, now_s=11.0).unlock_requested)
        d_ok = tracker.step(pts3, now_s=12.1)
        self.assertTrue(d_ok.unlock_requested)
        self.assertEqual(d_ok.command, WheelchairCommand.STOP)
        self.assertFalse(tracker.step(pts3, now_s=13.0, estop_latched=True).unlock_requested)
        self.assertFalse(tracker.step(pts3, now_s=13.0, safety_locked=True).unlock_requested)

    def test_motion_v4_0_5s_hold_and_immediate_stop_priority(self) -> None:
        mv4 = ARGUSMotionV4Hybrid(
            v2_checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
            move_hysteresis_frames=2,
            hold_duration_s=0.50,
            max_frame_age_s=0.40,
        )
        self.assertTrue(mv4.initialize())

        # Non-mobility mode & safety_locked always enforce STOP
        palm = _make_hand_skeleton("open_palm")
        lm_palm = HandLandmarkResult(
            hand_detected=True, valid=True, landmarks=palm, normalized_features=None,
            handedness="Right", handedness_score=0.95, timestamp_ms=1000, inference_latency_ms=1.0,
        )
        d_mode = mv4.step(lm_palm, frame_timestamp_s=1.0, now_s=1.0, mode_is_mobility=False)
        self.assertEqual(d_mode.command, WheelchairCommand.STOP)
        self.assertEqual(d_mode.reason, "non_mobility_mode_stop")

        d_lock = mv4.step(lm_palm, frame_timestamp_s=1.0, now_s=1.0, safety_locked=True)
        self.assertEqual(d_lock.command, WheelchairCommand.STOP)
        self.assertEqual(d_lock.reason, "safety_locked_stop")

        # OPEN_PALM bypasses hold delay immediately to STOP
        d_stop = mv4.step(lm_palm, frame_timestamp_s=1.0, now_s=1.05, armed=True)
        self.assertEqual(d_stop.command, WheelchairCommand.STOP)
        self.assertFalse(d_stop.emergency_stop)

        # CLOSED_FIST immediately latches E-STOP even after one frame
        fist = _make_hand_skeleton("closed_fist")
        lm_fist = HandLandmarkResult(
            hand_detected=True, valid=True, landmarks=fist, normalized_features=None,
            handedness="Right", handedness_score=0.95, timestamp_ms=1100, inference_latency_ms=1.0,
        )
        d_fist = mv4.step(lm_fist, frame_timestamp_s=1.1, now_s=1.12, armed=True)
        self.assertEqual(d_fist.command, WheelchairCommand.STOP)

    def test_head_control_research_never_arms_or_moves(self) -> None:
        self.assertFalse(MOBILITY_INTEGRATION_ALLOWED)
        self.assertFalse(EYE_CLOSURE_ARMING_ALLOWED)
        ext = HeadControlResearchExtractor(eye_closed_hold_s=2.0)

        lms_open = _mock_face_landmarks(ear_height=0.025)
        f_open = FaceLandmarkResult(
            face_detected=True, valid=True,
            eye_geometry=extract_eye_geometry(lms_open, image_width=640, image_height=480),
            timestamp_ms=100, inference_latency_ms=1.0,
        )
        res_open = ext.extract(f_open, raw_landmarks=lms_open, now_s=1.0)
        self.assertFalse(res_open.can_control_mobility)
        self.assertFalse(res_open.can_arm_or_unlock)

        # Sustained 2s eye closure is diagnostic-only and never unlocks/arms
        lms_closed = _mock_face_landmarks(ear_height=0.002)
        f_closed = FaceLandmarkResult(
            face_detected=True, valid=True,
            eye_geometry=extract_eye_geometry(lms_closed, image_width=640, image_height=480),
            timestamp_ms=200, inference_latency_ms=1.0,
        )
        ext.extract(f_closed, raw_landmarks=lms_closed, now_s=2.0)
        res_2s = ext.extract(f_closed, raw_landmarks=lms_closed, now_s=4.2)
        self.assertEqual(res_2s.cue, HeadControlCue.EYES_CLOSED_2S)
        self.assertFalse(res_2s.can_control_mobility)
        self.assertFalse(res_2s.can_arm_or_unlock)

    def test_colab_v4_18_cells_ast_and_smoke(self) -> None:
        zpath = Path("exports/ARGUS_GazeNet_V4_Colab.zip")
        with zipfile.ZipFile(zpath, "r") as zf:
            nb = json.loads(zf.read("ARGUS_GazeNet_V4_Colab.ipynb").decode("utf-8"))
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code_cells), 18)
            for cell in code_cells:
                src = "".join(cell["source"])
                if not src.lstrip().startswith("!"):
                    # Replace colab ! lines if mixed before AST parse
                    py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("!")]
                    ast.parse("\n".join(py_lines))
            with tempfile.TemporaryDirectory() as td:
                zf.extractall(td)
                proc = subprocess.run(
                    [sys.executable, "train_colab_v4.py", "--smoke-test", "--out-dir", "smoke_out"],
                    cwd=td, capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                out = json.loads(proc.stdout.strip())
                self.assertTrue(out["smoke_ok"])

    def test_collect_hand_dataset_audit_only_supports_vocab_flag(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/collect_hand_dataset.py", "--audit-only", "--vocabulary-version", "p16_reach_exp"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["total_records"], 4200)


if __name__ == "__main__":
    unittest.main()
