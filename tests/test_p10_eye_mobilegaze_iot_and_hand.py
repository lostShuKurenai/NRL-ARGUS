"""P10 regression tests: IoT hand telemetry, eye root fixes, MobileGaze, collector, lab & hand baselines."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from src.eye.base import EyeState
from src.eye.features import extract_eye_geometry
from src.gaze import (
    CURRENT_GAZE_CALIBRATION_SCHEMA,
    GazeCalibrationProfile,
    GazeInferenceConfig,
    GazeInferenceEngine,
    backup_calibration_file,
    extract_screen_feature_vector,
)
from src.gaze.mobilegaze import (
    MobileGazeMobileNetV2,
    MobileGazeMobileOneS0,
    decode_mobilegaze_bins,
    extract_face_crop_for_mobilegaze,
    load_mobilegaze_pytorch_checkpoint,
)
from src.gaze.personalized_dataset import (
    PersonalizedGazeSample,
    build_randomized_target_schedule,
    check_sample_quality,
    evaluate_personalized_gaze_sessions,
    save_personalized_samples_jsonl,
)
from src.gaze.screen_calibration import (
    FixationDetector,
    LinearRidgeScreenCalibrator,
    RidgeScreenCalibrator,
    evaluate_four_quadrant_reliability,
    load_screen_calibration,
    rolling_cursor_jitter_px,
    save_screen_calibration,
    screen_calibration_path_for_backend,
)
from src.hand import HandGestureLabel
from src.hand.geometric_baseline import classify_hand_geometric_directional
from src.iot.dashboard import DASHBOARD_HTML
from src.iot.protocol import LocalIoTStateStore
from tests.test_eye_and_gaze import _mock_face_landmarks


class TestP10EyeMobileGazeIoTAndHand(unittest.TestCase):
    def test_task1_iot_live_hand_telemetry_protocol_and_read_only_html(self) -> None:
        store = LocalIoTStateStore(heartbeat_timeout_s=2.5)
        with self.assertRaises(ValueError):
            store.record_heartbeat({"hand_landmarks": [[0.1, 0.2, 0.0]], "actual_motor_command": "STOP"})

        hb = store.record_heartbeat(
            {
                "device_id": "test_argus",
                "hand_gesture": "point_up",
                "stable_gesture": "point_up",
                "hand_confidence": 0.91,
                "proposed_command": "FORWARD",
                "simulated_direction": "FORWARD",
                "actual_motor_command": "STOP",
                "armed": True,
                "emergency_stop": False,
                "tracking_available": True,
                "hand_tracking_available": True,
                "safety_rejection_reason": "",
                "active_hand_model": "hand_mlp_v2_selected.pt",
            },
            now_s=100.0,
        )
        self.assertTrue(hb["ok"])
        snap = store.snapshot(now_s=100.2)
        telem = snap["telemetry"]
        self.assertEqual(telem["hand_gesture"], "point_up")
        self.assertEqual(telem["stable_gesture"], "point_up")
        self.assertAlmostEqual(telem["hand_confidence"], 0.91, places=3)
        self.assertEqual(telem["proposed_command"], "FORWARD")
        self.assertEqual(telem["simulated_direction"], "FORWARD")
        self.assertEqual(telem["actual_motor_command"], "STOP")
        self.assertTrue(telem["armed"])
        self.assertFalse(telem["emergency_stop"])
        self.assertEqual(snap["counts"]["total"], 0)  # Telemetry never creates persistent patient requests

        # Connection becomes stale / DISCONNECTED when updates stop
        stale_snap = store.snapshot(now_s=105.0)
        self.assertFalse(stale_snap["connection"]["connected"])
        self.assertEqual(stale_snap["connection"]["status"], "DISCONNECTED")

        self.assertIn("Live Mobility", DASHBOARD_HTML)
        self.assertIn("dirArrow", DASHBOARD_HTML)
        self.assertIn("telemFreshBadge", DASHBOARD_HTML)

    def test_task2_and_6_roll_aligned_features_backups_fixation_and_strict_gate(self) -> None:
        # Rotate face landmarks 10 degrees in image XY -> roll-aligned canthal ratios remain stable
        lms = _mock_face_landmarks(iris_x_offset=0.0, iris_y_offset=-0.01)
        g0 = extract_eye_geometry(lms, image_width=640, image_height=480)
        # Apply true 2D Euclidean rotation in pixel space (640x480) -> roll-aligned ratios stay exact
        theta = np.radians(10.0)
        c, s = float(np.cos(theta)), float(np.sin(theta))
        rot_lms = []
        for pt in lms:
            dx = (pt.x - 0.5) * 640.0
            dy = (pt.y - 0.5) * 480.0
            nx = 0.5 + (c * dx - s * dy) / 640.0
            ny = 0.5 + (s * dx + c * dy) / 480.0
            ns = type(pt)(x=nx, y=ny, z=pt.z)
            rot_lms.append(ns)
        g_rot = extract_eye_geometry(rot_lms, image_width=640, image_height=480)
        self.assertTrue(g0.valid and g_rot.valid)
        self.assertAlmostEqual(g0.iris_rel_x, g_rot.iris_rel_x, places=4)
        self.assertAlmostEqual(g0.iris_rel_y, g_rot.iris_rel_y, places=4)

        # Backup + per-backend screen calibration isolation + >=90% quadrant gate
        with tempfile.TemporaryDirectory() as tmp:
            p_geo = screen_calibration_path_for_backend("geometric", Path(tmp))
            cal = RidgeScreenCalibrator().fit(
                np.array([[0.0, 0.0], [-0.1, 0.1], [0.1, -0.1], [-0.1, -0.1], [0.1, 0.1]], dtype=np.float32),
                np.array([[0.5, 0.5], [0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32),
            )
            cal.gaze_backend = "geometric"
            save_screen_calibration(
                p_geo, cal, recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.02, validation_ang_deg=1.1, gaze_backend="geometric"
            )
            save_screen_calibration(
                p_geo, cal, recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.02, validation_ang_deg=1.1, gaze_backend="geometric"
            )
            self.assertTrue(p_geo.is_file())
            self.assertIsNone(load_screen_calibration(p_geo, expected_backend="mobilegaze_mobilenetv2"))
            self.assertIsNotNone(load_screen_calibration(p_geo, expected_backend="geometric"))

            # Explicitly test backup helper
            bak = backup_calibration_file(p_geo, Path(tmp) / "backups")
            self.assertIsNotNone(bak)
            self.assertTrue(bak.is_file())

        # 75% (3/4) quadrant accuracy MUST fail the >=90% gate -> DIAGNOSTIC_ONLY
        val_f = np.array([[-0.1, 0.1], [0.1, 0.1], [-0.1, -0.1], [0.1, 0.1]], dtype=np.float32)  # last one points BR->Meal wrong
        val_gt = np.array([[0.28, 0.28], [0.72, 0.28], [0.28, 0.72], [0.72, 0.72]], dtype=np.float32)
        mode_q, ok_q, q_acc = evaluate_four_quadrant_reliability(cal, val_f, val_gt)
        self.assertEqual(mode_q, "DIAGNOSTIC_ONLY")
        self.assertFalse(ok_q)
        self.assertLess(q_acc, 0.90)

        # FixationDetector & rolling jitter
        fix = FixationDetector()
        self.assertEqual(fix.update((0.50, 0.50), tracking_state="ACTIVE", now_s=1.0), 0.0)
        dur = fix.update((0.505, 0.505), tracking_state="ACTIVE", now_s=2.2)
        self.assertAlmostEqual(dur, 1.2, places=2)
        self.assertAlmostEqual(fix.update(None, tracking_state="BLINK_HOLD", now_s=2.4), 1.2, places=2)
        self.assertEqual(fix.update(None, tracking_state="TRACKING_LOST", now_s=3.0), 0.0)
        self.assertGreater(rolling_cursor_jitter_px([(0.5, 0.5), (0.51, 0.5)], (1200, 800)), 0.0)

    def test_task3_mobilegaze_adapter_and_unified_engine_fallback(self) -> None:
        m_v2 = MobileGazeMobileNetV2().eval()
        m_one = MobileGazeMobileOneS0().eval()
        x = torch.randn(1, 3, 448, 448)
        ly, lp = m_v2(x)
        self.assertEqual(ly.shape, (1, 90))
        self.assertEqual(lp.shape, (1, 90))
        ly2, lp2 = m_one(x)
        self.assertEqual(ly2.shape, (1, 90))

        # Test bin decoding: uniform or peaked at bin 45 (= 45*4 - 180 = 0 deg)
        peak_0 = torch.full((90,), -50.0)
        peak_0[45] = 20.0
        yr, pr = decode_mobilegaze_bins(peak_0, peak_0)
        self.assertAlmostEqual(yr, 0.0, places=3)
        self.assertAlmostEqual(pr, 0.0, places=3)

        # Face crop preprocessing
        lms = _mock_face_landmarks()
        img = np.full((480, 640, 3), 128, dtype=np.uint8)
        crop = extract_face_crop_for_mobilegaze(img, lms)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape, (3, 448, 448))

        # Safe checkpoint save/load + fallback on missing checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "mobilenetv2.pt"
            torch.save(m_v2.state_dict(), ckpt_p)
            loaded_m, meta = load_mobilegaze_pytorch_checkpoint(ckpt_p, arch="mobilenetv2")
            self.assertEqual(meta["arch"], "mobilenetv2")
            eng_ok = GazeInferenceEngine(
                GazeInferenceConfig(backend="mobilegaze_mobilenetv2", checkpoint_path=ckpt_p)
            )
            self.assertTrue(eng_ok.initialize())
            self.assertEqual(eng_ok.active_backend, "mobilegaze_mobilenetv2")
            self.assertFalse(eng_ok.fallback_active)

            eng_missing = GazeInferenceEngine(
                GazeInferenceConfig(backend="mobilegaze_mobilenetv2", checkpoint_path=Path(tmp) / "missing.pt")
            )
            self.assertTrue(eng_missing.initialize())
            self.assertEqual(eng_missing.active_backend, "geometric")
            self.assertTrue(eng_missing.fallback_active)

    def test_task4_personalized_collector_quality_filters_and_session_eval(self) -> None:
        sched = build_randomized_target_schedule(25, repeats=2, include_validation=True, seed=7)
        self.assertEqual(len(sched), 54)  # 25*2 fit + 4 val

        lms = _mock_face_landmarks(iris_x_offset=0.0, ear_height=0.025)
        geom = extract_eye_geometry(lms, image_width=640, image_height=480)
        ok1, r1, vec = check_sample_quality(geom, eye_state=EyeState.OPEN)
        self.assertTrue(ok1, msg=r1)
        # Immediate identical frame blocked as near-duplicate
        ok_dup, r_dup, _ = check_sample_quality(geom, eye_state=EyeState.OPEN, prev_vec=vec)
        self.assertFalse(ok_dup)
        self.assertEqual(r_dup, "near_duplicate_frame")
        # Blink / closed eyes rejected
        ok_bl, r_bl, _ = check_sample_quality(geom, eye_state=EyeState.CLOSED)
        self.assertFalse(ok_bl)
        self.assertIn("blink", r_bl)

        # Synthetic 2-session dataset comparison (Linear Ridge vs Poly Ridge vs PyTorch MLP)
        rng = np.random.default_rng(11)
        samples = []
        for sid in ("s01", "s02"):
            for role, _, tx, ty in build_randomized_target_schedule(9, repeats=1, include_validation=True):
                for _ in range(4):
                    yaw = (tx - 0.5) * 0.16 + float(rng.normal(0.0, 0.002))
                    pitch = (0.5 - ty) * 0.14 + float(rng.normal(0.0, 0.002))
                    samples.append(
                        PersonalizedGazeSample(
                            participant_id="p001",
                            session_id=sid,
                            split_role=role,
                            target_name="T",
                            target_x=tx,
                            target_y=ty,
                            iris_rel_x=0.5 - yaw / 1.4,
                            iris_rel_y=0.5 - pitch / 1.1,
                            left_ear=0.30,
                            right_ear=0.30,
                            head_yaw_rad=0.01,
                            head_pitch_rad=-0.01,
                            head_roll_rad=0.0,
                            backend="geometric",
                            backend_yaw_rad=yaw,
                            backend_pitch_rad=pitch,
                            timestamp_s=1.0,
                        )
                    )
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_p = Path(tmp) / "s01.jsonl"
            save_personalized_samples_jsonl(jsonl_p, samples)
            self.assertTrue(jsonl_p.is_file())
        rep = evaluate_personalized_gaze_sessions(samples, feature_mode="7d")
        self.assertIsNotNone(rep["independent_target_comparison"])
        self.assertIsNotNone(rep["session_held_out_comparison"])
        self.assertIn("linear_ridge", rep["independent_target_comparison"])
        self.assertIn("poly_ridge", rep["independent_target_comparison"])
        self.assertIn("pytorch_mlp", rep["independent_target_comparison"])

    def test_task7_and_8_eye_lab_collector_and_hand_baselines(self) -> None:
        # Standalone Eye Tracking Lab must run cleanly without webcam/hand
        proc_lab = subprocess.run(
            [sys.executable, "scripts/run_eye_diagnostic.py", "--no-camera", "--headless", "--max-frames", "2"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_lab.returncode, 0, msg=proc_lab.stderr)
        self.assertIn("[EYE LAB]", proc_lab.stdout)

        # Geometric hand baseline check on canonical synthetic closed_fist & point_up
        fist = np.zeros((21, 3), dtype=np.float32)
        fist[:, 0] = 0.5
        fist[:, 1] = 0.5
        self.assertEqual(classify_hand_geometric_directional(fist).label, HandGestureLabel.CLOSED_FIST)

        up = np.full((21, 3), 0.5, dtype=np.float32)
        up[0, 1] = 0.70
        up[5, 1] = 0.55
        up[6, 1] = 0.45
        up[8, 1] = 0.25  # index pointing strongly up (-Y)
        up[9:21, 1] = 0.65
        self.assertEqual(classify_hand_geometric_directional(up).label, HandGestureLabel.POINT_UP)

        rep_hand = json.loads(Path("reports/hand_p10_baseline_comparison.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_hand["v3_auto_promoted"])

        rep_staged = json.loads(Path("reports/gazenet_staged_cpu_report.json").read_text(encoding="utf-8"))
        self.assertFalse(rep_staged["default_gaze_backend_changed"])
        self.assertEqual(rep_staged["stage_a"]["preprocessing"]["accepted_samples"], 7499)
        self.assertTrue(rep_staged["stage_b"]["executed"])
        self.assertEqual(rep_staged["stage_b"]["preprocessing"]["accepted_samples"], 14997)
        self.assertTrue(Path(rep_staged["stage_a"]["checkpoint_path"]).is_file())
        self.assertTrue(Path(rep_staged["stage_b"]["checkpoint_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
