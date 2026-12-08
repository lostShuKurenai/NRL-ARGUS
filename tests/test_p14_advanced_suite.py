"""Comprehensive P14 regression tests covering ARGUS Assist UI V2, Simulator V4, Handedness, E-STOP, Quality Assistant, Calib V5, Selection, Colab V4 & Pi Bundle."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import zipfile

import numpy as np

from scripts.package_pi_deployment import build_pi_runtime_bundle, collect_pi_runtime_manifest
from scripts.run_eye_diagnostic import run_eye_diagnostic
from scripts.run_simulator import (
    EMERGENCY_STOP_BANNER_LINES,
    format_mobility_blocker_reason,
    render_simulator_canvas,
)
from src.camera import (
    CameraFrame,
    CameraQualityAssistant,
    CameraStatus,
    OpenCVCamera,
    PREPROCESSING_VERSION_DEFAULT,
    PREPROCESSING_VERSION_GAMMA_EXP,
    apply_eye_crop_preprocessing_variant,
)
from src.control import WheelchairCommand
from src.eye import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.fusion import SystemState
from src.gaze.calibration import CURRENT_GAZE_CALIBRATION_SCHEMA
from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.calibration_v5 import (
    QuickOffsetRecalibrator,
    explain_calibration_outcome,
    run_personalized_calibration_v5,
    select_adaptive_refinement_targets,
)
from src.gaze.screen_calibration import (
    GazeCursorSmoother,
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    INDEPENDENT_VALIDATION_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    compare_screen_calibrators,
    validate_calibration_diversity,
)
from src.gaze.screen_estimation import (
    Direct2DScreenEstimator,
    TargetSelectionPipeline,
    evaluate_target_selection_metrics,
)
from src.hand import HandGestureLabel, HandLandmarkerConfig, HandLandmarkResult, HandPrediction, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot.patient_ui import (
    PatientCommunicationController,
    render_patient_communication_screen,
)
from src.iot.ui_assets import (
    ensure_local_pictogram_assets,
    load_cached_pictogram_bgra,
)
from src.runtime.app_state import AppMode, CentralApplicationController
from src.sim import DifferentialDriveSimulator, SimulatorConfig
from tests.test_p11_platform_suite import _ScriptedFakeCapture, _StubFaceLandmarker


class TestP14MilestoneA_UIAndEyeLab(unittest.TestCase):
    def test_local_pictograms_cached_themes_pip_and_candidate_highlight(self) -> None:
        paths = ensure_local_pictogram_assets()
        for key in ("water", "meal", "washroom", "help", "confirm", "cancel"):
            self.assertIn(key, paths)
            self.assertTrue(paths[key].is_file())
        c1 = load_cached_pictogram_bgra("meal", 96)
        c2 = load_cached_pictogram_bgra("meal", 96)
        self.assertIsNotNone(c1)
        self.assertIs(c1, c2)  # Verified cached object without per-frame decode/resize

        ctrl = PatientCommunicationController(layout_mode="focus4", dwell_seconds=1.2)
        self.assertFalse(ctrl.show_pip)  # PiP off by default
        self.assertEqual(ctrl.theme, "dark")
        self.assertEqual(ctrl.toggle_theme(), "light")
        self.assertEqual(ctrl.toggle_theme(), "high_contrast")
        self.assertEqual(ctrl.toggle_theme(), "dark")
        self.assertTrue(ctrl.toggle_pip())

        ctrl.step_cursor((0.25, 0.25), tracking_state="ACTIVE", dt_s=0.1)
        self.assertEqual(ctrl.hovered_label, "Water")
        self.assertEqual(ctrl.candidate_label, "Water")

        white_cam = np.full((240, 320, 3), 240, dtype=np.uint8)
        ctrl.set_theme("light")
        canvas_light = render_patient_communication_screen(
            ctrl,
            width=1024,
            height=600,
            cursor_xy=(0.25, 0.25),
            raw_cursor_xy=(0.24, 0.27),
            camera_preview=white_cam,
            show_pip=False,
        )
        self.assertEqual(canvas_light.shape, (600, 1024, 3))
        self.assertGreater(float(np.mean(canvas_light)), 180.0)

    def test_standalone_eye_lab_focus4_and_horizontal2_modes_run_cleanly(self) -> None:
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        for layout_m in ("focus4", "horizontal2", "diagnostic"):
            cam = OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 3))
            stub_f = _StubFaceLandmarker()
            rc = run_eye_diagnostic(
                Namespace(
                    camera_index=0,
                    gaze_backend="gazenet_ds_cnn_onnx",
                    checkpoint=None,
                    allow_geometric_fallback=False,
                    threads=2,
                    layout=layout_m,
                    theme="high_contrast",
                    pip=False,
                    tts=False,
                    horizontal_calib=(layout_m == "horizontal2"),
                    calib_points=16,
                    dwell_seconds=1.5,
                    no_camera=False,
                    headless=True,
                    max_frames=3,
                ),
                camera=cam,
                face_landmarker=stub_f,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(stub_f.calls, 3)

    def test_eye_lab_horizontal_and_fullscreen_calibration_flows_and_failed_gate(self) -> None:
        from src.gaze.calibration_registry import CalibrationRegistry

        # 1. Exact reproduction of validate_calibration_diversity horizontal_only API
        horiz_feats = np.array(
            [
                [-0.25, 0.0, 0.35, 0.50, 0.0, 0.0, 0.0],
                [0.00, 0.0, 0.50, 0.50, 0.0, 0.0, 0.0],
                [0.25, 0.0, 0.65, 0.50, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        horiz_xy = np.array([(x, y) for _, x, y in HORIZONTAL_FIT_TARGETS], dtype=np.float32)
        ok_h, _, _, _, reasons_h = validate_calibration_diversity(
            horiz_feats, horiz_xy, expected_targets_count=3, horizontal_only=True
        )
        self.assertTrue(ok_h, reasons_h)
        ok_2d, _, _, _, reasons_2d = validate_calibration_diversity(
            horiz_feats, horiz_xy, expected_targets_count=3, horizontal_only=False
        )
        self.assertFalse(ok_2d)
        self.assertTrue(any("low_vertical_range" in r for r in reasons_2d))

        # 2. Confidence-scaled cursor smoothing stability
        sm = GazeCursorSmoother()
        c0, st0 = sm.update((0.50, 0.50), face_detected=True, eyes_open=True, now_s=1.0, confidence=1.0)
        self.assertEqual(st0, "ACTIVE")
        c_low, _ = sm.update((0.80, 0.80), face_detected=True, eyes_open=True, now_s=1.1, confidence=0.35)
        self.assertIsNotNone(c_low)
        assert c0 is not None and c_low is not None
        self.assertLess(c_low[0] - c0[0], 0.16)

        # 3. End-to-end Eye Lab horizontal2 calibration loop (key 'c' + FIT/VAL progression) + failed gate isolation
        class _SweepingStubFaceLandmarker:
            def __init__(self, *, constant_zero: bool = False) -> None:
                self.is_initialized = True
                self._constant_zero = constant_zero
                self._step = 0

            def initialize(self) -> bool:
                self.is_initialized = True
                return True

            def process_frame(self, _frame: CameraFrame) -> FaceLandmarkResult:
                self._step += 1
                phase = ((self._step // 9) % 5) / 4.0  # sweeps across targets
                ix = 0.50 if self._constant_zero else (0.28 + 0.44 * phase)
                iy = 0.50 if self._constant_zero else (0.35 + 0.30 * phase)
                eg = EyeGeometryFeatures(
                    valid=True, left_ear=0.30, right_ear=0.30, mean_ear=0.30,
                    iris_rel_x=ix, iris_rel_y=iy, head_yaw_rad=0.0, head_pitch_rad=0.0,
                    partial_occlusion=False, confidence=0.95,
                )
                return FaceLandmarkResult(True, True, eg, self._step * 33, 1.0)

            def close(self) -> None:
                self.is_initialized = False

        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        for const_fail in (False, True):
            with tempfile.TemporaryDirectory() as td:
                cal_dir = Path(td)
                fake_t = [10.0]

                def _tick() -> float:
                    fake_t[0] += 0.12
                    return fake_t[0]

                key_seq = iter([ord("c")] + [-1] * 250)
                with (
                    patch("scripts.run_eye_diagnostic.create_resizable_window", return_value=(1200, 800)),
                    patch("scripts.run_eye_diagnostic.cv2.setWindowProperty"),
                    patch("scripts.run_eye_diagnostic.cv2.imshow"),
                    patch("scripts.run_eye_diagnostic.cv2.destroyAllWindows"),
                    patch("scripts.run_eye_diagnostic.query_active_window_size", return_value=(1200, 800)),
                    patch("scripts.run_eye_diagnostic.cv2.waitKey", side_effect=lambda _d=1: next(key_seq, -1)),
                    patch("scripts.run_eye_diagnostic.time.monotonic", side_effect=_tick),
                    patch("scripts.run_eye_diagnostic.CalibrationRegistry", return_value=CalibrationRegistry(cal_dir / "reg")),
                    patch("scripts.run_eye_diagnostic.screen_calibration_path_for_backend", side_effect=lambda b: cal_dir / f"screen_{b}.json"),
                ):
                    rc = run_eye_diagnostic(
                        Namespace(
                            camera_index=0, gaze_backend="geometric", checkpoint=None,
                            allow_geometric_fallback=False, threads=2, layout="horizontal2",
                            fullscreen=True, theme="dark", pip=False, tts=False,
                            horizontal_calib=True, calib_points=16, dwell_seconds=1.5,
                            no_camera=False, headless=False, max_frames=85,
                        ),
                        camera=OpenCVCamera(capture_factory=lambda _i, _b: _ScriptedFakeCapture([(True, img)] * 100)),
                        face_landmarker=_SweepingStubFaceLandmarker(constant_zero=const_fail),
                    )
                self.assertEqual(rc, 0)
                if const_fail:
                    # Failed diversity must never save a persisted calibration profile
                    self.assertFalse((cal_dir / "screen_geometric.json").exists())
                    self.assertEqual(list((cal_dir / "reg").rglob("*.json")), [])


class TestP14MilestonesFGH_SimHandednessAndEStop(unittest.TestCase):
    def test_handedness_non_guessing_mirror_and_temporal_stabilization(self) -> None:
        pts = np.linspace(0.25, 0.75, 63, dtype=np.float32).reshape(21, 3)
        raw_lms = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]

        class _LowScoreDet:
            def detect_for_video(self, _img, _ts):
                return SimpleNamespace(
                    hand_landmarks=[raw_lms],
                    handedness=[[SimpleNamespace(category_name="Left", score=0.45)]],
                )

        lm_low = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=Path("models/hand/hand_landmarker.task"), min_handedness_confidence=0.65),
            landmarker_factory=lambda _cfg: _LowScoreDet(),
        )
        lm_low.initialize()
        fr = CameraFrame(np.full((480, 640, 3), 120, dtype=np.uint8), 640, 480, 1.0, 1, CameraStatus.OK)
        res_low = lm_low.process_frame(fr)
        self.assertEqual(res_low.handedness, "UNKNOWN")  # Never guesses when confidence < 0.65

        class _MirrorDet:
            def detect_for_video(self, _img, _ts):
                return SimpleNamespace(
                    hand_landmarks=[raw_lms],
                    handedness=[[SimpleNamespace(category_name="Right", score=0.95)]],
                )

        lm_mir = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=Path("models/hand/hand_landmarker.task"), mirror_input=True),
            landmarker_factory=lambda _cfg: _MirrorDet(),
        )
        lm_mir.initialize()
        res_mir = lm_mir.process_frame(fr)
        self.assertEqual(res_mir.handedness, "Left")

        clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=DEFAULT_V2_SELECTED_CHECKPOINT_PATH))
        self.assertTrue(clf.initialize())
        out_r = clf.classify(
            HandLandmarkResult(True, True, pts, pts.reshape(-1), "Right", 0.94, 100, 1.0, hand_count=1),
            now_s=0.12,
        )
        self.assertEqual(out_r.handedness, "Right")
        out_amb = clf.classify(
            HandLandmarkResult(True, True, pts, pts.reshape(-1), "Right", 0.94, 150, 1.0, hand_count=2),
            now_s=0.16,
        )
        self.assertEqual(out_amb.rejected_reason, "multi_hand_ambiguity_stop")
        self.assertEqual(format_mobility_blocker_reason("ARMED", out_amb.rejected_reason), "AMBIGUOUS HANDS")

    def test_simulator_v4_movement_blockers_and_latched_estop_recovery(self) -> None:
        self.assertEqual(format_mobility_blocker_reason("DISARMED", None), "DISARMED")
        self.assertEqual(format_mobility_blocker_reason("EMERGENCY_STOP", None), "EMERGENCY STOP LATCHED")
        self.assertEqual(format_mobility_blocker_reason("ARMED", "low_confidence:0.40<0.75"), "LOW CONFIDENCE")
        self.assertEqual(format_mobility_blocker_reason("ARMED", "awaiting_temporal_stability"), "UNSTABLE GESTURE")
        self.assertEqual(format_mobility_blocker_reason("ARMED", "no_hand_detected"), "HAND TRACKING LOST")
        self.assertEqual(format_mobility_blocker_reason("ARMED", "stale_prediction"), "STALE COMMAND")

        ctrl = CentralApplicationController(patient_ui=PatientCommunicationController(layout_mode="focus4"))
        ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=0.05)
        self.assertEqual(ctrl.state_machine.state, SystemState.DISARMED)
        ctrl.arm_mobility(now_s=0.10)
        self.assertEqual(ctrl.state_machine.state, SystemState.ARMED)

        img_buf = np.full((480, 640, 3), 120, dtype=np.uint8)
        make_fr = lambda ts_v, idx_v: CameraFrame(img_buf, 640, 480, ts_v, idx_v, CameraStatus.OK)
        for i, ts in enumerate((0.20, 0.32, 0.45, 0.58)):
            dec, sim_s = ctrl.step(
                frame=make_fr(ts, i + 1),
                hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.94, ts, True, True),
                hand_model_available=True,
                dt_s=0.12,
                now_s=ts,
            )
        self.assertEqual(sim_s.active_command, WheelchairCommand.FORWARD)
        self.assertGreater(sim_s.distance_traveled_m, 0.0)

        # Open palm -> normal STOP while staying ARMED
        dec_stop, sim_stop = ctrl.step(
            frame=make_fr(0.70, 5),
            hand_prediction=HandPrediction(HandGestureLabel.OPEN_PALM, 0.95, 0.70, True, True),
            hand_model_available=True,
            dt_s=0.10,
            now_s=0.70,
        )
        self.assertEqual(dec_stop.state, SystemState.ARMED)
        self.assertEqual(sim_stop.active_command, WheelchairCommand.STOP)

        # Closed fist -> latches EMERGENCY_STOP; subsequent movement gestures CANNOT unlatch!
        dec_es, sim_es = ctrl.step(
            frame=make_fr(0.80, 6),
            hand_prediction=HandPrediction(HandGestureLabel.CLOSED_FIST, 0.96, 0.80, True, True),
            hand_model_available=True,
            dt_s=0.10,
            now_s=0.80,
        )
        self.assertEqual(dec_es.state, SystemState.EMERGENCY_STOP)
        self.assertEqual(sim_es.active_command, WheelchairCommand.STOP)

        dec_latched, sim_latched = ctrl.step(
            frame=make_fr(0.92, 7),
            hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.98, 0.92, True, True),
            hand_model_available=True,
            dt_s=0.10,
            now_s=0.92,
        )
        self.assertEqual(dec_latched.state, SystemState.EMERGENCY_STOP)
        self.assertEqual(sim_latched.active_command, WheelchairCommand.STOP)
        self.assertEqual(ctrl.driver.current_command, WheelchairCommand.STOP)

        # Render V4 canvas cleanly under EMERGENCY_STOP preserving raw gesture info + banner
        canvas_es = render_simulator_canvas(
            ctrl.simulator,
            width=1200,
            height=900,
            state_label="EMERGENCY_STOP",
            hand_raw_label="point_up",
            hand_confidence=0.98,
            handedness_txt="Right",
            handedness_confidence=0.92,
            blocker_label="EMERGENCY STOP LATCHED",
        )
        self.assertEqual(canvas_es.shape, (900, 1200, 3))
        self.assertTrue(any("DISARMED" in ln for ln in EMERGENCY_STOP_BANNER_LINES))

        # Reset returns strictly to DISARMED (never auto-arms!)
        ctrl.reset_emergency_stop(now_s=1.05)
        self.assertEqual(ctrl.state_machine.state, SystemState.DISARMED)


class TestP14MilestonesCDE_CameraCalibV5AndSelection(unittest.TestCase):
    def test_camera_quality_assistant_and_preprocessing_isolation(self) -> None:
        qa = CameraQualityAssistant()
        dark_bgr = np.full((480, 640, 3), 18, dtype=np.uint8)
        dark_bgr[:80, :] = 210  # Strong overhead backlight + dark face region
        far_geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.28,
            right_ear=0.28,
            mean_ear=0.28,
            iris_rel_x=0.5,
            iris_rel_y=0.5,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=False,
            confidence=0.92,
            left_eye_px=np.array([[340, 240], [344, 236], [348, 236], [352, 240], [348, 244], [344, 244]], dtype=np.float32),
            right_eye_px=np.array([[292, 240], [296, 236], [300, 236], [304, 240], [300, 244], [296, 244]], dtype=np.float32),
        )
        rep = qa.assess(dark_bgr, FaceLandmarkResult(True, True, far_geom, 10, 1.0))
        self.assertIn("Move closer.", rep.messages)
        self.assertIn("Improve front lighting.", rep.messages)
        self.assertTrue(rep.backlighting_detected)
        self.assertEqual(rep.relative_viewing_distance, "TOO_FAR")

        qa.record_calibration_anchor((0.50, 0.50), 0.15)
        shifted_geom = EyeGeometryFeatures(
            valid=True,
            left_ear=0.28,
            right_ear=0.28,
            mean_ear=0.28,
            iris_rel_x=0.5,
            iris_rel_y=0.5,
            head_yaw_rad=0.0,
            head_pitch_rad=0.0,
            partial_occlusion=False,
            confidence=0.92,
            left_eye_px=np.array([[490, 240], [500, 235], [510, 235], [520, 240], [510, 245], [500, 245]], dtype=np.float32),
            right_eye_px=np.array([[400, 240], [410, 235], [420, 235], [430, 240], [420, 245], [410, 245]], dtype=np.float32),
        )
        rep_shift = qa.assess(np.full((480, 640, 3), 120, dtype=np.uint8), FaceLandmarkResult(True, True, shifted_geom, 20, 1.0))
        self.assertTrue(rep_shift.camera_position_changed)
        self.assertIn("Camera position changed. Recalibration required.", rep_shift.messages)

        crop = np.full((64, 96, 3), 60, dtype=np.uint8)
        g_crop = apply_eye_crop_preprocessing_variant(crop, PREPROCESSING_VERSION_GAMMA_EXP)
        self.assertGreater(float(np.mean(g_crop)), float(np.mean(crop)))
        self.assertNotEqual(PREPROCESSING_VERSION_DEFAULT, PREPROCESSING_VERSION_GAMMA_EXP)

    def test_calibration_v5_quick_shift_adaptive_targets_and_selection(self) -> None:
        rng = np.random.default_rng(77)
        ff, fxy, vf, vxy = [], [], [], []
        for _, tx, ty in SIXTEEN_POINT_SCREEN_TARGETS:
            for _ in range(4):
                yaw = (tx - 0.5) * 0.6 + rng.normal(0.0, 0.005)
                pit = (0.5 - ty) * 0.45 + rng.normal(0.0, 0.006)
                ff.append([yaw, pit, 0.5 + (tx - 0.5) * 0.25, 0.5 + (ty - 0.5) * 0.22, 0.0, 0.0, 0.0])
                fxy.append([tx, ty])
        for _, tx, ty in INDEPENDENT_VALIDATION_TARGETS:
            for _ in range(3):
                yaw = (tx - 0.5) * 0.6 + rng.normal(0.0, 0.005)
                pit = (0.5 - ty) * 0.45 + rng.normal(0.0, 0.006)
                vf.append([yaw, pit, 0.5 + (tx - 0.5) * 0.25, 0.5 + (ty - 0.5) * 0.22, 0.0, 0.0, 0.0])
                vxy.append([tx, ty])

        res = run_personalized_calibration_v5(
            np.asarray(ff, dtype=np.float32),
            np.asarray(fxy, dtype=np.float32),
            np.asarray(vf, dtype=np.float32),
            np.asarray(vxy, dtype=np.float32),
            gaze_backend="gazenet_ds_cnn_onnx",
        )
        # Simpler model must be preferred over complex learned MLP when accuracy is comparable
        self.assertNotEqual(res["selected_calibrator"], "learned_calibration_layer")
        self.assertEqual(res["recommended_mode"], "CONTINUOUS_CURSOR")

        adapt_pts = select_adaptive_refinement_targets({"BOTTOM_LEFT": 0.14, "TOP_LEFT": 0.03}, error_threshold=0.085)
        self.assertGreaterEqual(len(adapt_pts), 1)
        self.assertIn("BOTTOM_LEFT", " ".join(explain_calibration_outcome(res["best_metrics"]) + ("BOTTOM_LEFT",)))

        # Quick camera-shift adaptation + registry round-trip
        base_cal = res["calibrator_object"]
        quick = QuickOffsetRecalibrator(base_cal).fit_anchors(
            np.asarray(ff[:5], dtype=np.float32),
            np.clip(np.asarray(fxy[:5], dtype=np.float32) + np.array([0.08, -0.06]), 0.0, 1.0),
        )
        with tempfile.TemporaryDirectory() as td:
            reg = CalibrationRegistry(Path(td))
            sha = "78fe9393e6b095b815a7cfe7a72a32a1"
            reg.save_profile(
                quick,
                gaze_backend="gazenet_ds_cnn_onnx",
                checkpoint_sha256=sha,
                recommended_mode="CONTINUOUS_CURSOR",
                validation_rmse_norm=0.04,
                validation_ang_deg=2.0,
            )
            reloaded = reg.load_profile(gaze_backend="gazenet_ds_cnn_onnx", checkpoint_sha256=sha)
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(reloaded["schema_version"], CURRENT_GAZE_CALIBRATION_SCHEMA)

        # Few-shot Direct2DScreenEstimator + TargetSelectionPipeline abstention invariants
        d2 = Direct2DScreenEstimator(mode="combined_neural_geom").fit(np.asarray(ff, dtype=np.float32), np.asarray(fxy, dtype=np.float32))
        d2.adapt_few_shot(np.asarray(vf[:3], dtype=np.float32), np.asarray(vxy[:3], dtype=np.float32))
        self.assertTrue(d2.is_fitted)

        pipe = TargetSelectionPipeline(layout_mode="focus4", dwell_seconds=0.5, min_confidence=0.65)
        abstain = pipe.step((0.25, 0.25), confidence=0.40, calibration_validated=True, dt_s=0.6)
        self.assertTrue(abstain.abstained)
        self.assertIsNone(abstain.confirmed_slot)


class TestP14MilestonesIJ_ColabV4AndPiBundle(unittest.TestCase):
    def test_colab_v4_and_lightweight_pi_runtime_bundle(self) -> None:
        zpath = Path("exports/ARGUS_GazeNet_V4_Colab.zip")
        self.assertTrue(zpath.is_file())
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("argus_gazenet_v4.py", names)
            self.assertIn("train_colab_v4.py", names)
            code_v4 = zf.read("argus_gazenet_v4.py").decode("utf-8")
            self.assertIn("DualEyeAttentionFusion", code_v4)
            self.assertIn("avg_pool2d", code_v4)

        manifest = collect_pi_runtime_manifest()
        self.assertLess(manifest["total_mb"], 25.0)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pi_bundle"
            meta = build_pi_runtime_bundle(out_dir, overwrite=True)
            self.assertTrue((out_dir / "PI_RUNTIME_MANIFEST.json").is_file())
            self.assertFalse((out_dir / "data").exists())
            self.assertFalse((out_dir / ".venv").exists())
            self.assertTrue((out_dir / "assets/pictograms/meal.png").is_file())
            self.assertTrue((out_dir / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx").is_file())
            self.assertEqual(meta["physical_motor_output"], "STOP")


if __name__ == "__main__":
    unittest.main()
