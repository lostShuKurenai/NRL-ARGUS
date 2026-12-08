"""Comprehensive automated P11 test suite across Vision V2, Temporal, Calibration, V3, Motion V4, UI, Sim, Care, Runtime, and Launcher."""

import json
from pathlib import Path
import tempfile
import unittest
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import torch

from scripts.argus_launcher import build_subcommand_argv, run_config_inspection, run_inprocess_diagnostics
from scripts.install_desktop_launcher import install_desktop_entry
from src.control.commands import WheelchairCommand
from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.calibration_registry import (
    CalibrationDriftMonitor,
    CalibrationRegistry,
    apply_user_confirmed_refinement,
    make_camera_signature,
)
from src.gaze.gaze_net_v3 import ARGUSGazeNetV3, ARGUSGazeNetV3Config, benchmark_v3_fp32_vs_int8_and_onnx
from src.gaze.screen_calibration import (
    ResidualPersonalizedCalibrator,
    RobustHuberScreenCalibrator,
    compare_screen_calibrators,
)
from src.gaze.temporal import (
    Kalman2DGazeFilter,
    OneEuroGazeFilter,
    TemporalSequenceRecorder,
    TinyGazeGRU,
    TinyGazeTCN,
    VelocityFixationFilter,
    benchmark_temporal_gaze_filters,
)
from src.gaze.vision_v2 import ARGUSVisionV2Engine, VisionV2Config, evaluate_gaze_signal_quality
from src.hand.base import HandGestureLabel
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.motion_v4 import ARGUSMotionV4Hybrid, compute_palm_orientation_and_ood, mirror_correct_landmarks
from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen
from src.iot.protocol import LocalIoTStateStore
from src.runtime.app_state import AppMode
from src.runtime.core_runtime import (
    HardenedRuntimeSupervisor,
    StructuredJsonFormatter,
    compute_workload_policy,
    validate_all_artifacts,
)
from src.runtime.pi_optimizer import benchmark_gazenet_v3_int8_summary, benchmark_hand_v2_fp32_vs_int8
from src.sim.simulator import DifferentialDriveSimulator, SimulatorConfig, obstacles_for_preset


class TestP11PlatformSuite(unittest.TestCase):
    """P11 unit, safety, reliability, and integration verification."""

    def test_vision_v2_quality_assessment_and_freeze_policy(self) -> None:
        geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.28,
            right_ear=0.28,
            mean_ear=0.28,
            iris_rel_x=0.52,
            iris_rel_y=0.50,
            head_yaw_rad=0.05,
            head_pitch_rad=0.03,
            partial_occlusion=False,
            confidence=0.92,
            head_roll_rad=0.01,
        )
        face_res = FaceLandmarkResult(
            face_detected=True,
            valid=True,
            eye_geometry=geom,
            timestamp_ms=1000,
            inference_latency_ms=1.0,
        )
        q_ok = evaluate_gaze_signal_quality(None, face_res, eye_state=EyeState.OPEN)
        self.assertFalse(q_ok.should_freeze_cursor)
        self.assertGreater(q_ok.overall_confidence, 0.45)

        q_blink = evaluate_gaze_signal_quality(None, face_res, eye_state=EyeState.CLOSED)
        self.assertTrue(q_blink.should_freeze_cursor)
        self.assertIn("CLOSED", str(q_blink.freeze_reason).upper())

        eng = ARGUSVisionV2Engine(VisionV2Config(primary_backend="geometric", fusion_enabled=False))
        status = eng.initialize()
        self.assertIn("geometric", status)
        pred = eng.predict(None, face_res, eye_state=EyeState.CLOSED, timestamp_s=1.0)
        self.assertTrue(pred["quality"].should_freeze_cursor)

    def test_temporal_filters_and_tiny_architectures(self) -> None:
        res = benchmark_temporal_gaze_filters()
        self.assertLess(
            res["filters"]["one_euro"]["static_jitter_norm"],
            res["unfiltered_static_jitter_norm"],
        )
        self.assertLess(
            res["filters"]["kalman_2d"]["static_jitter_norm"],
            res["unfiltered_static_jitter_norm"],
        )
        self.assertEqual(res["filters"]["one_euro"]["lost_tracking_leaks"], 0)
        self.assertFalse(res["neural_temporal_architectures"]["tiny_gaze_gru"]["trained_on_genuine_sequences"])

        for f in (OneEuroGazeFilter(), Kalman2DGazeFilter(), VelocityFixationFilter()):
            pos1, st1 = f.update((0.4, 0.5), face_detected=True, eyes_open=True, now_s=0.1)
            self.assertEqual(st1, "ACTIVE")
            self.assertIsNotNone(pos1)
            pos2, st2 = f.update(None, face_detected=False, eyes_open=False, now_s=0.2)
            self.assertEqual(st2, "TRACKING_LOST")
            self.assertIsNone(pos2)

        x = torch.randn(2, 12, 4)
        self.assertEqual(TinyGazeGRU()(x).shape, (2, 12, 2))
        self.assertEqual(TinyGazeTCN()(x).shape, (2, 12, 2))

        with tempfile.TemporaryDirectory() as tmp:
            rec_denied = TemporalSequenceRecorder(out_dir=Path(tmp), consent_granted=False)
            self.assertFalse(
                rec_denied.append(
                    timestamp_s=0.1,
                    raw_xy=(0.5, 0.5),
                    yaw_rad=0.01,
                    pitch_rad=0.02,
                    confidence=0.95,
                    target_xy=(0.5, 0.5),
                )
            )
            self.assertIsNone(rec_denied.flush_jsonl())

            rec = TemporalSequenceRecorder(out_dir=Path(tmp), consent_granted=True)
            self.assertTrue(
                rec.append(
                    timestamp_s=0.1,
                    raw_xy=(0.5, 0.5),
                    yaw_rad=0.01,
                    pitch_rad=0.02,
                    confidence=0.95,
                    target_xy=(0.5, 0.5),
                )
            )
            saved = rec.flush_jsonl()
            self.assertIsNotNone(saved)
            self.assertTrue(saved.is_file())

    def test_calibration_5_regressors_registry_drift_and_confirmed_refinement(self) -> None:
        rng = np.random.default_rng(7)
        feats = rng.normal(0.0, 0.2, size=(24, 6)).astype(np.float32)
        targets = np.clip(0.5 + 1.2 * feats[:, :2], 0.05, 0.95).astype(np.float32)
        huber = RobustHuberScreenCalibrator()
        huber.fit(feats, targets)
        self.assertEqual(huber.predict(feats).shape, (24, 2))

        comp = compare_screen_calibrators(feats, targets, feats[:8], targets[:8], filter_outliers=False)
        for key in ("linear_ridge_metrics", "ridge_metrics", "robust_metrics", "residual_metrics", "learned_metrics"):
            self.assertIn(key, comp)

        with tempfile.TemporaryDirectory() as tmp:
            reg = CalibrationRegistry(root_dir=Path(tmp))
            cam_sig = make_camera_signature(640, 480, "MJPG")
            p = reg.save_profile(
                huber,
                user_id="alice",
                gaze_backend="geometric",
                camera_signature=cam_sig,
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.03,
                validation_ang_deg=1.1,
            )
            self.assertTrue(p.is_file())
            self.assertEqual(len(reg.list_profiles()), 1)
            loaded = reg.load_profile(user_id="alice", gaze_backend="geometric", camera_signature=cam_sig)
            self.assertIsNotNone(loaded)
            # Wrong camera signature must NOT silently mix profiles
            self.assertIsNone(reg.load_profile(user_id="alice", gaze_backend="geometric", camera_signature="1280x720_YUYV"))

            # Refinement requires explicit user confirmation
            self.assertIsNone(apply_user_confirmed_refinement(huber, feats[:6], targets[:6], user_confirmed=False))
            refined = apply_user_confirmed_refinement(
                huber, feats[:6], targets[:6], user_confirmed=True, save_path=p
            )
            self.assertIsInstance(refined, ResidualPersonalizedCalibrator)

        drift = CalibrationDriftMonitor(window_size=8, drift_threshold_norm=0.05)
        for _ in range(5):
            rep = drift.record_anchor_observation((0.5, 0.5), (0.7, 0.7))
        self.assertTrue(rep.drift_detected)

    def test_gazenet_v3_uncertainty_quantization_and_colab_v3_zip(self) -> None:
        m = ARGUSGazeNetV3(ARGUSGazeNetV3Config())
        l_eye = torch.randn(2, 3, 36, 60)
        r_eye = torch.randn(2, 3, 36, 60)
        geom = torch.randn(2, 8)
        pred, log_var = m.forward_with_uncertainty(l_eye, r_eye, geom)
        self.assertEqual(pred.shape, (2, 2))
        self.assertEqual(log_var.shape, (2, 2))

        q_res = benchmark_v3_fp32_vs_int8_and_onnx(m, n_iters=5)
        self.assertIn("fp32_vs_int8_parity_deg", q_res)

        v3_zip = Path("exports/ARGUS_GazeNet_V3_Colab.zip")
        self.assertTrue(v3_zip.is_file())
        with zipfile.ZipFile(v3_zip, "r") as zf:
            names = set(zf.namelist())
        self.assertIn("notebooks/ARGUS_GazeNet_V3_Research.ipynb", names)
        self.assertIn("src/gaze/gaze_net_v3.py", names)

    def test_motion_v4_mirror_ood_and_stop_priority(self) -> None:
        pts = np.zeros((21, 3), dtype=np.float32)
        pts[0] = [0.2, 0.6, 0.0]
        pts[5] = [0.15, 0.45, 0.0]
        pts[9] = [0.2, 0.4, 0.0]
        pts[17] = [0.25, 0.46, 0.01]
        mir, handed = mirror_correct_landmarks(pts, handedness="Right", camera_mirrored=True)
        self.assertAlmostEqual(float(mir[0, 0]), 0.8, places=4)
        self.assertEqual(handed, "Left")

        # Degenerate tiny palm -> OOD rejected safely
        tiny = np.zeros((21, 3), dtype=np.float32)
        _, _, ood, _ = compute_palm_orientation_and_ood(tiny)
        self.assertTrue(ood)

        mv4 = ARGUSMotionV4Hybrid()
        stale_lm = HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=pts,
            normalized_features=None,
            handedness="Right",
            handedness_score=0.95,
            timestamp_ms=1000,
            inference_latency_ms=1.0,
        )
        dec_stale = mv4.step(stale_lm, frame_timestamp_s=1.0, now_s=5.0)
        self.assertTrue(dec_stale.stale_rejected)
        self.assertEqual(dec_stale.command, WheelchairCommand.STOP)

    def test_argus_assist_bilingual_theme_keyboard_predictor_and_history(self) -> None:
        store = LocalIoTStateStore()
        ctrl = PatientCommunicationController(iot_store=store, enable_tts=False)
        # Preserve original quick grid 8 labels default
        self.assertEqual(
            [b.label for b in ctrl.buttons],
            ["Water", "Meal", "Washroom", "Medicine request", "Assistance", "Repositioning", "Emergency help", "Cancel"],
        )
        ctrl.set_language("hi")
        self.assertIn("Pani", ctrl.display_label("Water"))
        ctrl.set_theme("high_contrast")
        ctrl.set_font_scale(1.25)
        ctrl.add_custom_phrase("Adjust pillow")
        ctrl.set_ui_page("extended_grid")
        ext_labels = [b.label for b in ctrl.buttons]
        self.assertIn("Pain", ext_labels)
        self.assertIn("Adjust pillow", ext_labels)

        ctrl.set_ui_page("keyboard")
        ctrl.trigger_button("P")
        ctrl.trigger_button("A")
        sug = ctrl.predict_next_words()
        self.assertIn("PAIN", sug)
        ctrl.trigger_button("SUG:PAIN")
        ctrl.trigger_button("SEND")
        self.assertEqual(len(ctrl.communication_history), 1)
        canvas = render_patient_communication_screen(ctrl, width=960, height=720)
        self.assertEqual(canvas.shape, (720, 960, 3))

    def test_argus_care_priority_filter_csv_and_analytics(self) -> None:
        store = LocalIoTStateStore()
        ok1, _, r1 = store.submit_request("Pain", source="ui")
        ok2, _, r2 = store.submit_request("Water", source="ui")
        self.assertTrue(ok1 and ok2)
        assert r1 is not None and r2 is not None
        self.assertEqual(r1.priority, "HIGH")
        self.assertEqual(r2.priority, "NORMAL")
        store.acknowledge_request(r1.request_id, acknowledged_by="Nurse")

        analytics = store.analytics_summary()
        self.assertEqual(analytics["total_requests"], 2)
        self.assertEqual(analytics["acknowledged_count"], 1)
        self.assertIsNotNone(analytics["mean_response_time_s"])
        csv_text = store.export_requests_csv()
        self.assertIn("Pain", csv_text)

        srv = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        srv.start(background=True)
        try:
            with urlopen(f"{srv.url}/api/analytics", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["total_requests"], 2)
            with urlopen(f"{srv.url}/api/requests?priority=HIGH", timeout=2.0) as resp:
                reqs = json.loads(resp.read().decode("utf-8"))["requests"]
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["request_type"], "Pain")
        finally:
            srv.stop()

    def test_simulator_v2_presets_ramps_and_fault_safety_stop(self) -> None:
        self.assertGreaterEqual(len(obstacles_for_preset("corridor")), 4)
        self.assertGreaterEqual(len(obstacles_for_preset("slalom")), 4)
        sim = DifferentialDriveSimulator(SimulatorConfig(obstacle_preset="slalom"))
        s1 = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=False)
        self.assertTrue(s1.simulated_only)
        # Smooth ramp does not instantaneously exceed forward_speed_mps * dt acceleration cap
        self.assertLess(s1.linear_speed_mps, sim.config.forward_speed_mps)

        sim.inject_fault(comms_loss=True)
        sf = sim.step(WheelchairCommand.FORWARD, 0.1, simulated_armed=True, emergency_stop=False)
        self.assertTrue(sf.comms_loss)
        self.assertEqual(sf.active_command, WheelchairCommand.STOP)
        self.assertEqual(sf.linear_speed_mps, 0.0)

    def test_core_runtime_corruption_isolation_optimizer_and_launcher(self) -> None:
        # Corrupted calibration file must not crash validate_all_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            bad_cal = Path(tmp) / "bad_cal.json"
            bad_cal.write_text("{corrupt json!!!", encoding="utf-8")
            bad_ckpt = Path(tmp) / "bad_ckpt.pt"
            torch.save({"state_dict": {"w": torch.tensor([float("nan")])}}, bad_ckpt)
            res = validate_all_artifacts(
                hand_checkpoint=bad_ckpt,
                gaze_calibration=bad_cal,
                screen_calibration=bad_cal,
            )
            statuses = {a["name"]: a["status"] for a in res["artifacts"]}
            self.assertEqual(statuses["hand_v2_checkpoint"], "CORRUPTED")
            self.assertEqual(statuses["gaze_calibration"], "CORRUPTED")

            desk = install_desktop_entry(output_dir=Path(tmp), profile="pi", dry_run=False)
            self.assertTrue(desk.is_file())

        pol_comm = compute_workload_policy(AppMode.COMMUNICATION, profile="pi", cpu_temp_c=80.0)
        self.assertFalse(pol_comm.enable_hand_pipeline)
        self.assertTrue(pol_comm.thermal_throttled)
        self.assertLessEqual(pol_comm.infer_hz, 8.0)

        sup = HardenedRuntimeSupervisor(max_consecutive_failures=2, cooldown_s=1.0)
        def _boom():
            raise RuntimeError("boom")
        ok1, _ = sup.guard_call("sub", _boom, now_s=1.0, fallback="STOP")
        ok2, _ = sup.guard_call("sub", _boom, now_s=1.1, fallback="STOP")
        ok3, fb = sup.guard_call("sub", lambda: "LIVE", now_s=1.2, fallback="STOP")
        self.assertFalse(ok1 or ok2 or ok3)
        self.assertEqual(fb, "STOP")
        self.assertEqual(sup.summary()["physical_motor_command"], "STOP")

        h_int8 = benchmark_hand_v2_fp32_vs_int8(warmup_iters=2, bench_iters=5, threads=2)
        self.assertEqual(h_int8["measurement_scope"], "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI")
        v3_int8 = benchmark_gazenet_v3_int8_summary(threads=2)
        self.assertIn("fp32_vs_int8_parity_deg", v3_int8)

        argv = build_subcommand_argv("assist", profile="pi")
        self.assertIn("--communication-only", argv)
        self.assertIn("--mode", argv)
        diag = run_inprocess_diagnostics(profile="pi", headless=True)
        self.assertEqual(diag["physical_motor_invariant"], "STOP")
        cfg = run_config_inspection(profile="pi")
        self.assertEqual(cfg["profile"], "pi")

        from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
        g_eng = GazeInferenceEngine(GazeInferenceConfig(backend="gazenet_ds_cnn"))
        self.assertTrue(g_eng.initialize())
        self.assertEqual(g_eng.active_backend, "gazenet_ds_cnn")
        self.assertFalse(g_eng.fallback_active)


class _ScriptedFakeCapture:
    """Minimal cv2.VideoCapture stand-in for testing real OpenCVCamera.read() loops."""

    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop, _val) -> bool:
        return True

    def get(self, prop: int) -> float:
        import cv2

        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self):
        if self._idx < len(self._frames):
            item = self._frames[self._idx]
            self._idx += 1
            return item
        return True, np.full((480, 640, 3), 128, dtype=np.uint8)

    def release(self) -> None:
        self._opened = False


class _NormLm:
    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


def _make_fake_478_face_landmarks():
    lms = [_NormLm(0.5, 0.5) for _ in range(478)]
    # Eye corners for extract_live_eye_crops_and_geom: left(362,263), right(33,133)
    lms[33] = _NormLm(0.36, 0.42)
    lms[133] = _NormLm(0.44, 0.42)
    lms[362] = _NormLm(0.56, 0.42)
    lms[263] = _NormLm(0.64, 0.42)
    lms[1] = _NormLm(0.50, 0.52)
    lms[152] = _NormLm(0.50, 0.72)
    return lms


class _StubFaceLandmarker:
    def __init__(self) -> None:
        self.is_initialized = True
        self.last_raw_landmarks = _make_fake_478_face_landmarks()
        self.calls = 0

    def initialize(self) -> bool:
        self.is_initialized = True
        return True

    def process_frame(self, frame):
        self.calls += 1
        geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.29,
            right_ear=0.29,
            mean_ear=0.29,
            iris_rel_x=0.49,
            iris_rel_y=0.50,
            head_yaw_rad=0.02,
            head_pitch_rad=-0.01,
            partial_occlusion=False,
            confidence=0.95,
            head_roll_rad=0.0,
        )
        return FaceLandmarkResult(
            face_detected=True,
            valid=True,
            eye_geometry=geom,
            timestamp_ms=int(round(frame.timestamp_s * 1000.0)),
            inference_latency_ms=1.2,
        )

    def close(self) -> None:
        self.is_initialized = False


class _StubHandLandmarker:
    def __init__(self) -> None:
        self.is_initialized = True
        self.calls = 0

    def initialize(self) -> bool:
        self.is_initialized = True
        return True

    def process_frame(self, frame):
        self.calls += 1
        pts = np.zeros((21, 3), dtype=np.float32)
        pts[0] = [0.5, 0.75, 0.0]
        pts[5] = [0.46, 0.55, 0.0]
        pts[9] = [0.50, 0.54, 0.0]
        pts[13] = [0.54, 0.55, 0.0]
        pts[17] = [0.58, 0.57, 0.0]
        for idx, (bx, by) in ((4, (0.40, 0.62)), (8, (0.46, 0.38)), (12, (0.50, 0.36)), (16, (0.54, 0.38)), (20, (0.58, 0.41))):
            pts[idx - 2] = [bx, by + 0.10, 0.0]
            pts[idx - 1] = [bx, by + 0.05, 0.0]
            pts[idx] = [bx, by, 0.0]
        return HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=pts,
            normalized_features=None,
            handedness="Right",
            handedness_score=0.96,
            timestamp_ms=int(round(frame.timestamp_s * 1000.0)),
            inference_latency_ms=1.0,
        )

    def close(self) -> None:
        self.is_initialized = False


class TestCameraFrameLoopRegression(unittest.TestCase):
    """Exercise actual application frame-processing loops via injectable OpenCVCamera fixtures."""

    def test_eye_lab_frame_loop_with_injectable_camera_and_both_backends(self) -> None:
        from argparse import Namespace
        from scripts.run_eye_diagnostic import render_eye_diagnostic_canvas, run_eye_diagnostic
        from src.camera import OpenCVCamera

        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        for backend in ("geometric", "gazenet_ds_cnn"):
            cam = OpenCVCamera(
                capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img), (True, img), (False, None), (True, img)])
            )
            stub_face = _StubFaceLandmarker()
            args = Namespace(
                camera_index=0,
                gaze_backend=backend,
                checkpoint=None,
                calib_points=9,
                dwell_seconds=1.5,
                no_camera=False,
                headless=True,
                max_frames=4,
            )
            rc = run_eye_diagnostic(args, camera=cam, face_landmarker=stub_face)
            self.assertEqual(rc, 0)
            self.assertEqual(stub_face.calls, 3)  # 3 valid frames + 1 READ_FAILED safely skipped
            self.assertFalse(cam.is_opened())  # released on exit

        canvas = render_eye_diagnostic_canvas(
            img,
            eye_geom=EyeGeometryFeatures(
                valid=True,
                left_ear=0.29,
                right_ear=0.29,
                mean_ear=0.29,
                iris_rel_x=0.5,
                iris_rel_y=0.5,
                head_yaw_rad=0.0,
                head_pitch_rad=0.0,
                partial_occlusion=False,
                confidence=0.95,
            ),
            active_backend="gazenet_ds_cnn",
            cursor_xy=(0.5, 0.5),
        )
        self.assertEqual(canvas.shape, (800, 1200, 3))

    def test_unified_argus_hand_sim_and_collector_loops_with_injectable_camera(self) -> None:
        from argparse import Namespace
        from scripts.collect_personalized_gaze import run_collect_personalized_gaze
        from scripts.run_argus import run_argus
        from scripts.run_hand_simulator_live import run_live_hand_simulator
        from src.camera import OpenCVCamera
        from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
        from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH

        img = np.full((480, 640, 3), 120, dtype=np.uint8)

        # 1. Unified ARGUS app (communication + mobility) using LatestFrameSlot over OpenCVCamera.read()
        for mode_name in ("communication", "mobility"):
            cam = OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 10))
            stub_face = _StubFaceLandmarker()
            stub_hand = _StubHandLandmarker()
            args = Namespace(
                profile="desktop",
                mode=mode_name,
                config=DEFAULT_PI_CONFIG_PATH,
                communication_only=False,
                full_ui=False,
                no_camera=False,
                fullscreen=False,
                window_width=1200,
                window_height=900,
                dashboard=False,
                no_dashboard=True,
                dashboard_port=8765,
                lan=False,
                auth_token=None,
                tls_cert=None,
                tls_key=None,
                db_path=Path("reports/test_caregiver_tmp.db"),
                gaze_backend="gazenet_ds_cnn",
                gazenet_checkpoint=None,
                hand_model=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
                dwell_seconds=1.5,
                calib_points=9,
                tts=False,
                demo=False,
                guided_hand=False,
                headless=True,
                max_frames=3,
            )
            rc = run_argus(args, camera=cam, face_landmarker=stub_face, hand_landmarker=stub_hand)
            self.assertEqual(rc, 0)
            if mode_name == "communication":
                self.assertGreaterEqual(stub_face.calls, 1)
            else:
                self.assertGreaterEqual(stub_hand.calls, 1)

        # 2. Standalone Hand Simulator AI loop (including READ_FAILED resilience)
        sim_cam = OpenCVCamera(
            capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img), (False, None), (True, img)])
        )
        stub_hand2 = _StubHandLandmarker()
        sim_args = Namespace(
            mode="ai",
            checkpoint=DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
            hand_model=Path("models/hand/hand_landmarker.task"),
            camera_index=0,
            fourcc="MJPG",
            buffer_size=1,
            guided=False,
            trials_per_class=1,
            output_report=Path("reports/unused_test_hand.json"),
            no_camera=False,
            headless=True,
            max_frames=3,
        )
        self.assertEqual(run_live_hand_simulator(sim_args, camera=sim_cam, hand_landmarker=stub_hand2), 0)
        self.assertEqual(stub_hand2.calls, 2)

        # 3. Personalized gaze collector frame loop (max_frames=3, settling -> zero disk writes)
        col_cam = OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 5))
        stub_face2 = _StubFaceLandmarker()
        with tempfile.TemporaryDirectory() as tmp:
            col_args = Namespace(
                participant_id="p_test",
                session_id="s_test",
                grid_points=9,
                repeats=1,
                samples_per_target=2,
                gaze_backend="geometric",
                checkpoint=None,
                out_dir=Path(tmp),
                report=Path(tmp) / "rep.json",
                camera_index=0,
                evaluate_only=False,
                no_camera=False,
                headless=True,
                max_frames=3,
            )
            self.assertEqual(run_collect_personalized_gaze(col_args, camera=col_cam, face_landmarker=stub_face2), 0)
            self.assertEqual(stub_face2.calls, 3)

    def test_fresh_canthal_vs_stale_schema_calibration_handling(self) -> None:
        from src.gaze.calibration import (
            CURRENT_GAZE_CALIBRATION_SCHEMA,
            GazeCalibrationProfile,
            assess_calibration_quality,
            is_current_canthal_calibration,
        )
        from src.gaze.inference import GazeInferenceConfig, GazeInferenceEngine
        from src.gaze.screen_calibration import (
            LinearRidgeScreenCalibrator,
            load_screen_calibration,
            save_screen_calibration,
        )

        stale_prof = GazeCalibrationProfile(
            mode="5_point",
            is_calibrated=True,
            center_x=0.47,
            center_y=0.38,
            img_left_threshold_x=0.46,
            img_right_threshold_x=0.49,
            up_threshold_y=0.26,
            down_threshold_y=0.50,
            calibration_schema_version="v2_head_compensated",
        )
        self.assertFalse(is_current_canthal_calibration(stale_prof))
        self.assertTrue(assess_calibration_quality(stale_prof)["schema_stale"])

        fresh_prof = GazeCalibrationProfile(
            mode="9_point",
            is_calibrated=True,
            center_x=0.50,
            center_y=0.50,
            img_left_threshold_x=0.44,
            img_right_threshold_x=0.56,
            up_threshold_y=0.43,
            down_threshold_y=0.57,
            calibration_schema_version=CURRENT_GAZE_CALIBRATION_SCHEMA,
        )
        self.assertTrue(is_current_canthal_calibration(fresh_prof))
        self.assertFalse(assess_calibration_quality(fresh_prof)["schema_stale"])

        with tempfile.TemporaryDirectory() as tmp:
            p_geo = Path(tmp) / "geo_cal.json"
            stale_prof.to_json(p_geo)
            eng_stale = GazeInferenceEngine(GazeInferenceConfig(backend="geometric", gaze_calibration_path=p_geo))
            eng_stale.initialize()
            self.assertFalse(eng_stale.calibration_compatible)

            fresh_prof.to_json(p_geo)
            eng_fresh = GazeInferenceEngine(GazeInferenceConfig(backend="geometric", gaze_calibration_path=p_geo))
            eng_fresh.initialize()
            self.assertTrue(eng_fresh.calibration_compatible)

            sc_path = Path(tmp) / "screen_calibration_gazenet_ds_cnn.json"
            cal = LinearRidgeScreenCalibrator().fit(
                np.array([[-0.1, -0.1], [0.1, -0.1], [-0.1, 0.1], [0.1, 0.1]], dtype=np.float32),
                np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]], dtype=np.float32),
            )
            save_screen_calibration(
                sc_path,
                cal,
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.02,
                validation_ang_deg=0.9,
                gaze_backend="gazenet_ds_cnn",
            )
            self.assertIsNotNone(load_screen_calibration(sc_path, require_current_schema=True, expected_backend="gazenet_ds_cnn"))
            self.assertIsNone(load_screen_calibration(sc_path, require_current_schema=True, expected_backend="geometric"))


if __name__ == "__main__":
    unittest.main()
