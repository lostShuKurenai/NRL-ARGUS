"""Unified NRL_ARGUS live application (Live AI Visualization, Patient UI, Sim, ARGUS Care)."""

import argparse
from collections import deque
import getpass
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import (
    CameraFrame,
    CameraSource,
    CameraStatus,
    DisplayViewportTransform,
    OpenCVCamera,
    create_resizable_window,
    is_exit_key,
    query_active_window_size,
)
from src.control import WheelchairCommand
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
    GazeCalibrationProfile,
    GazeInferenceConfig,
    GazeInferenceEngine,
    assess_calibration_quality,
    extract_screen_feature_vector,
)
from src.gaze.calibration_registry import CalibrationRegistry, make_camera_signature
from src.gaze.personalized_dataset import check_sample_quality
from src.gaze.screen_calibration import (
    DEFAULT_SCREEN_CALIBRATION_PATH,
    HORIZONTAL_FIT_TARGETS,
    HORIZONTAL_VAL_TARGETS,
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    PAGINATED9_VALIDATION_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    FixationDetector,
    GazeCursorSmoother,
    IndependentXYRidgeCalibrator,
    compare_screen_calibrators,
    evaluate_calibration_layout_matrix,
    evaluate_four_quadrant_reliability,
    evaluate_horizontal_only_reliability,
    get_screen_calibration_targets,
    is_calibration_compatible_with_window,
    load_screen_calibration,
    save_screen_calibration,
    screen_calibration_path_for_backend,
    select_weak_region_recalibration_targets,
    snap_to_four_quadrant_tile,
    validate_calibration_diversity,
)
from src.hand import DEFAULT_HAND_MODEL_PATH, HandGestureLabel, HandLandmarkerConfig, MediaPipeHandLandmarker
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.iot import (
    CaregiverDashboardServer,
    LocalIoTStateStore,
    PatientCommunicationController,
    discover_local_lan_ip,
    format_smartphone_pairing_info,
)
from src.reach.companion import ESP32CompanionContract, VirtualCompanionController
from src.reach.mqtt_transport import (
    ArgusLinkMQTTBridge,
    MQTTBrokerConfig,
    MockMQTTTransport,
    PahoMQTTTransport,
)
from src.reach.speech import SpeechQueueService
from src.runtime import (
    AppMode,
    CentralApplicationController,
    LatestFrameSlot,
    PiDeploymentConfig,
    StartupHealthReport,
    configure_bounded_cpu_threads,
)
from src.runtime.demo import DEMO_LABEL, run_competition_demo_sequence
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH, load_reach_profile
from src.runtime.unified_ui import (
    annotate_live_webcam_preview,
    hit_test_nav_tab,
    render_unified_argus_frame,
)

WINDOW_TITLE = "NRL_ARGUS - Unified Live Assistive Control (PHYSICAL MOTORS DISABLED)"
GUIDED_HAND_SEQUENCE: Tuple[str, ...] = (
    "open_palm",
    "closed_fist",
    "point_up",
    "point_left",
    "point_right",
    "point_down",
    "other_hand",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS Unified Assistive Application")
    parser.add_argument("--profile", choices=("desktop", "pi"), default="desktop")
    parser.add_argument("--reach-profile", default=None, help="Optional named profile from configs/argus_reach_profiles.json")
    parser.add_argument("--mode", choices=("communication", "mobility", "diagnostics"), default="communication")
    parser.add_argument("--config", type=Path, default=DEFAULT_PI_CONFIG_PATH)
    parser.add_argument("--communication-only", action="store_true", help="Lock app to stationary communication-only mode")
    parser.add_argument("--layout", choices=("focus4", "horizontal2", "paginated9", "grid9", "diagnostic", "legacy"), default="focus4", help="Patient UI layout mode")
    parser.add_argument("--theme", choices=("dark", "light", "high_contrast"), default="dark", help="ARGUS Assist UI theme")
    parser.add_argument("--pip", action="store_true", help="Enable small webcam picture-in-picture in Focus4/Horizontal2 (off by default)")
    parser.add_argument("--scan-seconds", type=float, default=4.5, help="Auto-scan interval (s) in horizontal2 layout")
    parser.add_argument("--no-auto-scan", action="store_true", help="Disable automatic page scanning in horizontal2")
    parser.add_argument("--full-ui", action="store_true", help="Start with 8-tile UI in legacy layout")
    parser.add_argument("--no-camera", action="store_true", help="Run without webcam (mouse/KB diagnostic or demo)")
    parser.add_argument("--fullscreen", action="store_true", help="Open UI fullscreen for 7-10 inch or patient screen")
    parser.add_argument("--window-width", type=int, default=1200)
    parser.add_argument("--window-height", type=int, default=900)
    parser.add_argument("--dashboard", action="store_true", default=True, help="Run integrated ARGUS Care dashboard")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable embedded caregiver dashboard server")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--lan", action="store_true", help="Expose ARGUS Care with token auth on local LAN")
    parser.add_argument("--auth-token", default=None, help="Optional fixed LAN auth token (else auto-generated)")
    parser.add_argument("--prompt-auth-token", action="store_true", help="Enter the LAN token privately without logging it")
    parser.add_argument("--intel-demo", action="store_true", help="Hide experimental demo controls and require requested live services")
    parser.add_argument("--tls-cert", type=Path, default=None, help="Optional TLS cert PEM for HTTPS LAN")
    parser.add_argument("--tls-key", type=Path, default=None, help="Optional TLS key PEM for HTTPS LAN")
    parser.add_argument("--db-path", type=Path, default=Path("reports/caregiver_requests.db"))
    parser.add_argument("--gaze-backend", choices=SUPPORTED_GAZE_BACKENDS, default="geometric")
    parser.add_argument("--gazenet-checkpoint", "--checkpoint", dest="gazenet_checkpoint", type=Path, default=None, help="Explicit gaze checkpoint path (PyTorch/ONNX)")
    parser.add_argument(
        "--allow-geometric-fallback",
        action="store_true",
        help="Explicitly allow fallback to geometric if neural backend fails to load (never silent)",
    )
    parser.add_argument("--threads", type=int, default=None, help="Optional CPU thread limit override")
    parser.add_argument("--hand-checkpoint", "--hand-model", dest="hand_model", type=Path, default=DEFAULT_V2_SELECTED_CHECKPOINT_PATH, help="Hand classifier checkpoint (.pt; --hand-model alias preserved)")
    parser.add_argument("--dwell-seconds", type=float, default=1.5)
    parser.add_argument("--calib-points", type=int, choices=(5, 9, 16, 25), default=9, help="Screen calibration grid size")
    parser.add_argument("--horizontal-calib", action="store_true", help="Use horizontal-only calibration/validation targets for horizontal2")
    parser.add_argument("--tts", action="store_true", help="Enable optional local Linux text-to-speech")
    parser.add_argument("--companion", action="store_true", help="Sync live Virtual Companion status with Care/Assist events")
    parser.add_argument("--mqtt", action="store_true", help="Enable ARGUS Link MQTT transport bridge (Mock unless --mqtt-broker given)")
    parser.add_argument("--mqtt-broker", default=None, help="Local Mosquitto broker host (optional; keeps Mock offline buffer if unset)")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="Local Mosquitto broker port")
    parser.add_argument("--mqtt-patient-id", default="p1", help="Scoped patient ID for MQTT topics")
    parser.add_argument("--demo", action="store_true", help="Run labelled competition demonstration sequence")
    parser.add_argument("--guided-hand", action="store_true", help="Start interactive 7-class hand gesture test in Mobility Sim")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--max-frames", type=int, default=None, help="Bounded loop limit for automated smoke tests")
    return parser.parse_args()


def _probe_calibration(path: Path, *, active_backend: str = "geometric") -> Tuple[str, str]:
    if active_backend != "geometric":
        return "NEURAL_REGISTRY", f"Screen calibration isolated by checkpoint SHA-256 for {active_backend}; press [C] if uncalibrated."
    if not path.is_file():
        return "UNCALIBRATED", f"Missing calibration file {path}"
    try:
        prof = GazeCalibrationProfile.from_json(path)
        diag = assess_calibration_quality(prof)
        grade = str(diag["quality_grade"])
        if diag.get("schema_stale"):
            return "STALE_REJECTED", (
                f"Refused stale calibration schema '{prof.calibration_schema_version}' (NOT activated silently). "
                "Press [C] for fresh Calibration V4."
            )
        return grade, str(diag["advice"])
    except Exception as exc:
        return "INVALID", str(exc)


def run_argus(
    args: argparse.Namespace,
    *,
    camera: Optional[CameraSource] = None,
    face_landmarker: Optional[Any] = None,
    hand_landmarker: Optional[Any] = None,
) -> int:
    reach_profile = None
    if getattr(args, "reach_profile", None):
        reach_profile = load_reach_profile(args.reach_profile)
        if reach_profile.is_pi_profile:
            args.profile = "pi"
        if getattr(args, "layout", "focus4") == "focus4" and reach_profile.assist_layout:
            args.layout = reach_profile.assist_layout
        if getattr(args, "gaze_backend", "geometric") == "geometric" and reach_profile.gaze_backend:
            args.gaze_backend = reach_profile.gaze_backend
        if reach_profile.communication_only_default or not reach_profile.can_arm_mobility:
            args.communication_only = True
        if getattr(args, "threads", None) is None:
            args.threads = reach_profile.inference_threads
        if not getattr(args, "mqtt_patient_id", None) or args.mqtt_patient_id == "p1":
            args.mqtt_patient_id = reach_profile.patient_id

    if args.profile == "pi":
        pi_cfg = PiDeploymentConfig.from_json(args.config) if args.config.is_file() else PiDeploymentConfig()
        n_threads = int(getattr(args, "threads", None) or pi_cfg.cpu_threads)
        configure_bounded_cpu_threads(n_threads)
        hand_hz, eye_hz = pi_cfg.hand_infer_hz, pi_cfg.eye_infer_hz
        cam_idx, cam_w, cam_h, cam_fps = pi_cfg.camera_index, pi_cfg.camera_width, pi_cfg.camera_height, pi_cfg.camera_target_fps
        fourcc, buf_sz = pi_cfg.camera_fourcc, pi_cfg.camera_buffer_size
    else:
        n_threads = int(getattr(args, "threads", None) or 4)
        configure_bounded_cpu_threads(n_threads)
        hand_hz, eye_hz = 25.0, 25.0
        cam_idx, cam_w, cam_h, cam_fps = 0, 640, 480, 30
        fourcc, buf_sz = "MJPG", 1
    if reach_profile is not None:
        cam_w, cam_h = reach_profile.camera_resolution

    slot: Optional[LatestFrameSlot] = None
    cam_ok = False
    if not args.no_camera:
        if camera is None:
            camera = OpenCVCamera(
                camera_index=cam_idx,
                width=cam_w,
                height=cam_h,
                target_fps=cam_fps,
                fourcc=fourcc,
                buffer_size=buf_sz,
            )
        cam_ok = camera.open()
        if cam_ok:
            slot = LatestFrameSlot(camera)
            slot.start()
        else:
            camera.release()
            camera = None

    hand_lm = (
        hand_landmarker
        if hand_landmarker is not None
        else (MediaPipeHandLandmarker(HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH, num_hands=2)) if not args.communication_only else None)
    )
    hand_clf = HandGestureClassifier(HandClassifierConfig(checkpoint_path=args.hand_model)) if not args.communication_only else None
    hand_ok = False
    if hand_lm is not None and hand_clf is not None and cam_ok:
        hm_ready = hand_lm.is_initialized if hasattr(hand_lm, "is_initialized") and hand_lm.is_initialized else hand_lm.initialize()
        hand_ok = hm_ready and hand_clf.initialize()
    elif hand_clf is not None and args.hand_model.is_file() and DEFAULT_HAND_MODEL_PATH.is_file():
        hand_ok = hand_clf.initialize()

    face_lm = face_landmarker or MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH, num_faces=1))
    if cam_ok and not face_lm.is_initialized:
        face_lm.initialize()
    intel_demo = getattr(args, "intel_demo", False)
    if intel_demo and not args.no_camera and not (cam_ok and face_lm.is_initialized):
        print("[ERROR] Camera or face tracker unavailable. Use Offline Fallback from the launcher.", file=sys.stderr)
        if slot is not None:
            slot.stop()
        if camera is not None:
            camera.release()
        if hand_lm is not None:
            hand_lm.close()
        return 1

    allow_fb = bool(getattr(args, "allow_geometric_fallback", False)) or (args.gaze_backend == "geometric")
    gaze_eng = GazeInferenceEngine(
        GazeInferenceConfig(
            backend=args.gaze_backend,
            checkpoint_path=args.gazenet_checkpoint,
            gaze_calibration_path=DEFAULT_GAZE_CALIBRATION_PATH,
            allow_geometric_fallback=allow_fb,
            cpu_threads=n_threads,
        )
    )
    gaze_init_ok = gaze_eng.initialize()
    if not gaze_init_ok:
        print(f"[ERROR] Gaze backend {args.gaze_backend!r} failed to load: {gaze_eng.last_error}", file=sys.stderr)
        print("[ERROR] Refusing silent fallback to geometric. Pass --allow-geometric-fallback to opt in.", file=sys.stderr)
        if camera is not None:
            if slot is not None:
                slot.stop()
            camera.release()
        if hand_lm is not None:
            hand_lm.close()
        if face_lm.is_initialized:
            face_lm.close()
        return 1
    gaze_model_ok = (gaze_eng.active_backend != "geometric") or gaze_eng.calibration_compatible
    cal_grade, cal_advice = _probe_calibration(DEFAULT_GAZE_CALIBRATION_PATH, active_backend=gaze_eng.active_backend)

    use_dash = bool(args.dashboard and not args.no_dashboard)
    iot_store: Optional[LocalIoTStateStore] = LocalIoTStateStore(db_path=args.db_path) if use_dash else None
    if intel_demo and args.no_camera and not use_dash:
        iot_store = LocalIoTStateStore()
    dash_srv: Optional[CaregiverDashboardServer] = None
    dash_status = "DISABLED"
    if use_dash and iot_store is not None:
        try:
            bind_host = "0.0.0.0" if args.lan else "127.0.0.1"
            dash_srv = CaregiverDashboardServer(
                host=bind_host,
                port=args.dashboard_port,
                store=iot_store,
                enable_lan=args.lan,
                auth_token=args.auth_token,
                tls_cert_path=args.tls_cert,
                tls_key_path=args.tls_key,
                enable_experimental_controls=not intel_demo,
            )
            dash_srv.start(background=True)
            lan_ip = discover_local_lan_ip()
            scheme = "https" if (args.tls_cert and args.tls_key) else "http"
            care_url = f"{scheme}://{lan_ip}:{dash_srv.port}" if args.lan else dash_srv.url
            dash_status = f"ACTIVE ({care_url})"
            print(format_smartphone_pairing_info(care_url, has_tls=bool(args.tls_cert and args.tls_key), lan_enabled=args.lan))
            if args.lan and not args.auth_token and dash_srv.auth_token:
                print(f"[ARGUS Care] Smartphone Token (enter on /login; NOT in QR): {dash_srv.auth_token}")
        except OSError as exc:
            dash_status = f"UNAVAILABLE ({exc})"
            if dash_srv is not None:
                dash_srv.stop()
            dash_srv = None
            if intel_demo:
                print(f"[ARGUS Care] {dash_status}", file=sys.stderr)
                if slot is not None:
                    slot.stop()
                if camera is not None:
                    camera.release()
                if hand_lm is not None:
                    hand_lm.close()
                if face_lm.is_initialized:
                    face_lm.close()
                return 1

    speech_svc: Optional[SpeechQueueService] = (
        SpeechQueueService(enabled=True, language="en") if args.tts else None
    )
    layout_val = getattr(args, "layout", "legacy")
    patient_ui = PatientCommunicationController(
        dwell_seconds=args.dwell_seconds,
        iot_store=iot_store,
        dashboard_url=dash_srv.url if dash_srv is not None else None,
        enable_tts=args.tts,
        speech_service=speech_svc,
        simple_mode=(not args.full_ui),
        theme=str(getattr(args, "theme", "dark")),
        layout_mode=layout_val,
        auto_scan_pages=not bool(getattr(args, "no_auto_scan", False)),
        horizontal_scan_interval_s=float(getattr(args, "scan_seconds", 4.5)),
        show_pip=bool(getattr(args, "pip", False)),
        auth_token=(dash_srv.auth_token if dash_srv is not None else getattr(args, "auth_token", None)),
    )
    if cam_ok and cal_grade in ("UNCALIBRATED", "INVALID"):
        patient_ui.set_gaze_selection_allowed(False, f"Calibration={cal_grade}: run [C] 9-pt screen calibration")

    enable_companion = bool(getattr(args, "companion", False)) or (
        reach_profile is not None and "ARGUS Companion" in reach_profile.modules_enabled
    )
    companion_ctrl: Optional[VirtualCompanionController] = None
    if enable_companion and iot_store is not None:
        companion_ctrl = VirtualCompanionController(
            speech_service=speech_svc,
            health_registry=iot_store.health_registry,
            hardware_contract=ESP32CompanionContract(physical_hardware_enabled=False),
            language="en",
        )

    enable_mqtt = bool(getattr(args, "mqtt", False) or getattr(args, "mqtt_broker", None)) or (
        reach_profile is not None and "ARGUS Link" in reach_profile.modules_enabled and reach_profile.requires_mqtt
    )
    mqtt_bridge: Optional[ArgusLinkMQTTBridge] = None
    last_mqtt_pub_t = -1e9
    if enable_mqtt and iot_store is not None:
        broker_host = getattr(args, "mqtt_broker", None)
        mqtt_cfg = MQTTBrokerConfig(
            broker_host=str(broker_host or "127.0.0.1"),
            broker_port=int(getattr(args, "mqtt_port", 1883)),
            patient_id=str(getattr(args, "mqtt_patient_id", "p1")),
            device_id=(reach_profile.device_id if reach_profile else f"nrl_argus_{args.profile}"),
        )
        mqtt_transport = PahoMQTTTransport(mqtt_cfg) if broker_host else MockMQTTTransport()
        mqtt_bridge = ArgusLinkMQTTBridge(store=iot_store, transport=mqtt_transport, config=mqtt_cfg)
        mqtt_bridge.start()

    ctrl = CentralApplicationController(
        patient_ui=patient_ui,
        communication_only=args.communication_only,
    )

    health = StartupHealthReport(
        camera_available=cam_ok,
        hand_model_available=hand_ok,
        gaze_model_available=gaze_model_ok,
        gaze_backend=gaze_eng.active_backend,
        gaze_fallback_active=gaze_eng.fallback_active,
        calibration_quality=cal_grade,
        calibration_advice=(
            f"FALLBACK ACTIVE ({gaze_eng.last_error}); {cal_advice}"
            if gaze_eng.fallback_active
            else cal_advice
        ),
        dashboard_status=dash_status,
        safety_state=ctrl.state_machine.state.value,
        app_mode=ctrl.app_mode.value,
        communication_only=ctrl.communication_only,
        physical_motor_command="STOP",
    )
    print("=== NRL_ARGUS Startup Health Check ===")
    print(json.dumps(health.to_dict(), indent=2))
    if gaze_eng.fallback_active:
        print(f"[WARNING] Explicit geometric fallback active: {gaze_eng.last_error}")

    if args.demo:
        demo_report = run_competition_demo_sequence(ctrl, store=iot_store)
        print("=== Competition Demonstration Verification ===")
        print(json.dumps(demo_report, indent=2))
        if args.headless:
            ctrl.shutdown()
            if slot is not None:
                slot.stop()
            if camera is not None:
                camera.release()
            if hand_lm is not None:
                hand_lm.close()
            if face_lm.is_initialized:
                face_lm.close()
            if dash_srv is not None:
                dash_srv.stop()
            return 0 if demo_report["all_stages_passed"] else 1

    if args.guided_hand and not args.communication_only:
        ctrl.switch_mode(AppMode.MOBILITY_SIM)
    elif args.mode == "mobility" and not args.communication_only:
        ctrl.switch_mode(AppMode.MOBILITY_SIM)
    elif args.mode == "diagnostics":
        ctrl.switch_mode(AppMode.DIAGNOSTICS)

    disp_w, disp_h = int(args.window_width), int(args.window_height)
    use_mouse = (not cam_ok) or args.no_camera
    use_kb_mobility = bool(args.no_camera or (not cam_ok) or (not hand_ok))
    mouse_xy: dict[str, Optional[Tuple[float, float]]] = {"xy": (0.5, 0.5)}
    kb_cmd: Optional[WheelchairCommand] = None

    def _switch_app_mode(target_mode: AppMode) -> bool:
        nonlocal kb_cmd
        kb_cmd = None
        if hand_clf is not None:
            hand_clf.reset_temporal_state()
        ok = ctrl.switch_mode(target_mode)
        return ok

    xform = DisplayViewportTransform(disp_w, disp_h, disp_w, disp_h)
    if not args.headless:
        disp_w, disp_h = create_resizable_window(WINDOW_TITLE, disp_w, disp_h)
        if args.fullscreen:
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        win_w, win_h = query_active_window_size(WINDOW_TITLE, disp_w, disp_h)
        xform = DisplayViewportTransform(disp_w, disp_h, win_w, win_h)

        def _on_mouse(event, x, y, _flags, _param) -> None:
            cur_w, cur_h = query_active_window_size(WINDOW_TITLE, disp_w, disp_h)
            cur_xf = DisplayViewportTransform(disp_w, disp_h, cur_w, cur_h)
            nx, ny = cur_xf.window_px_to_norm(x, y)
            mouse_xy["xy"] = (nx, ny)
            if event == cv2.EVENT_LBUTTONDOWN:
                if getattr(ctrl.patient_ui, "layout_mode", "legacy") != "focus4" or ctrl.app_mode != AppMode.COMMUNICATION:
                    nav_target = hit_test_nav_tab(nx, ny)
                    if nav_target is not None:
                        _switch_app_mode(nav_target)
                        return
                if use_mouse and ctrl.app_mode == AppMode.COMMUNICATION:
                    hit = next((b.label for b in ctrl.patient_ui.buttons if b.contains(nx, ny)), None)
                    if hit is not None:
                        ctrl.patient_ui.trigger_button(hit)

        cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)

    blink_det = TimestampBlinkDetector()
    smoother = GazeCursorSmoother()
    fixation_det = FixationDetector()
    fit_targets_grid = get_screen_calibration_targets(args.calib_points, randomize=True, seed=42)
    cam_sig = make_camera_signature(cam_w, cam_h, fourcc or "MJPG")
    scr_geom = f"{disp_w}x{disp_h}"
    cal_registry = CalibrationRegistry()
    screen_cal_path = screen_calibration_path_for_backend(gaze_eng.active_backend)
    loaded_screen_cal = cal_registry.load_profile(
        user_id="p001",
        gaze_backend=gaze_eng.active_backend,
        camera_signature=cam_sig,
        checkpoint_sha256=gaze_eng.checkpoint_sha256,
        screen_geometry=scr_geom,
    )
    if loaded_screen_cal is None:
        loaded_screen_cal = load_screen_calibration(
            screen_cal_path,
            require_current_schema=True,
            expected_backend=gaze_eng.active_backend,
            expected_checkpoint_sha256=gaze_eng.checkpoint_sha256,
        )
    def _make_screen_cal_meta(
        *,
        recommended_mode: str = "UNCALIBRATED",
        validation_rmse_norm: Optional[float] = None,
        horizontal_only_approved: bool = False,
        discrete_fallback_enabled: bool = False,
        schema_version: str = CURRENT_GAZE_CALIBRATION_SCHEMA,
    ) -> Dict[str, Any]:
        return {
            "recommended_mode": str(recommended_mode),
            "gaze_backend": str(gaze_eng.active_backend),
            "checkpoint_sha256": gaze_eng.checkpoint_sha256,
            "schema_version": str(schema_version),
            "validation_rmse_norm": validation_rmse_norm,
            "horizontal_only_approved": bool(horizontal_only_approved),
            "discrete_fallback_enabled": bool(discrete_fallback_enabled),
        }

    def _save_active_screen_cal(
        cal_obj: Any,
        *,
        recommended_mode: str,
        validation_rmse_norm: float,
        validation_ang_deg: float,
        discrete_fallback_enabled: bool = False,
        quadrant_accuracy: Optional[float] = None,
        horizontal_only_approved: bool = False,
        horizontal_accuracy: Optional[float] = None,
        calibration_v4_metrics: Optional[Dict[str, Any]] = None,
        layout_approvals_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cal_registry.save_profile(
            cal_obj,
            gaze_backend=gaze_eng.active_backend,
            camera_signature=cam_sig,
            checkpoint_sha256=gaze_eng.checkpoint_sha256,
            screen_geometry=scr_geom,
            recommended_mode=recommended_mode,
            validation_rmse_norm=validation_rmse_norm,
            validation_ang_deg=validation_ang_deg,
            discrete_fallback_enabled=discrete_fallback_enabled,
            quadrant_accuracy=quadrant_accuracy,
            horizontal_only_approved=horizontal_only_approved,
            horizontal_accuracy=horizontal_accuracy,
            calibration_v4_metrics=calibration_v4_metrics,
            layout_approvals=layout_approvals_dict,
        )
        save_screen_calibration(
            screen_cal_path,
            cal_obj,
            recommended_mode=recommended_mode,
            validation_rmse_norm=validation_rmse_norm,
            validation_ang_deg=validation_ang_deg,
            discrete_fallback_enabled=discrete_fallback_enabled,
            gaze_backend=gaze_eng.active_backend,
            quadrant_accuracy=quadrant_accuracy,
            horizontal_only_approved=horizontal_only_approved,
            horizontal_accuracy=horizontal_accuracy,
            display_size=(disp_w, disp_h),
            checkpoint_sha256=gaze_eng.checkpoint_sha256,
            calibration_v4_metrics=calibration_v4_metrics,
            layout_approvals=layout_approvals_dict,
        )
        return _make_screen_cal_meta(
            recommended_mode=recommended_mode,
            validation_rmse_norm=validation_rmse_norm,
            horizontal_only_approved=horizontal_only_approved,
            discrete_fallback_enabled=discrete_fallback_enabled,
        )

    def _is_layout_approved_for_ui(layout_name: str, approvals: Dict[str, Any]) -> bool:
        lname = str(layout_name).strip().lower()
        if approvals.get("continuous_2d_approved"):
            if lname == "grid9":
                return bool(approvals.get("grid9_approved", False) and ctrl.patient_ui.is_grid9_gaze_ready())
            return True
        if lname == "paginated9":
            return bool(approvals.get("paginated9_approved", False))
        if lname == "focus4":
            return bool(approvals.get("focus4_approved", False))
        if lname == "horizontal2":
            return bool(approvals.get("horizontal2_approved", False))
        return False

    win_compat, win_compat_reason = is_calibration_compatible_with_window(loaded_screen_cal, disp_w, disp_h)
    if loaded_screen_cal is not None and not win_compat:
        loaded_screen_cal = None
        ctrl.patient_ui.set_gaze_selection_allowed(False, f"Window geometry changed ({win_compat_reason}): recalibrate [C]")
    active_screen_calibrator = loaded_screen_cal["calibrator"] if loaded_screen_cal else None
    discrete_quadrant_fallback = bool(loaded_screen_cal["discrete_fallback_enabled"]) if loaded_screen_cal else False
    horiz_only_approved = bool(loaded_screen_cal.get("horizontal_only_approved", False)) if loaded_screen_cal else False
    full_2d_approved = False
    layout_approvals: Dict[str, Any] = (
        dict(loaded_screen_cal["layout_approvals"])
        if isinstance(loaded_screen_cal, dict) and isinstance(loaded_screen_cal.get("layout_approvals"), dict)
        else {}
    )
    screen_cal_meta: Dict[str, Any] = (
        _make_screen_cal_meta(
            recommended_mode=str(loaded_screen_cal.get("recommended_mode", "UNCALIBRATED")),
            validation_rmse_norm=loaded_screen_cal.get("validation_rmse_norm"),
            horizontal_only_approved=horiz_only_approved,
            discrete_fallback_enabled=discrete_quadrant_fallback,
            schema_version=str(loaded_screen_cal.get("schema_version", CURRENT_GAZE_CALIBRATION_SCHEMA)),
        )
        if isinstance(loaded_screen_cal, dict)
        else _make_screen_cal_meta(recommended_mode="UNCALIBRATED")
    )
    if loaded_screen_cal is not None:
        if loaded_screen_cal["recommended_mode"] == "CONTINUOUS_CURSOR":
            full_2d_approved = True
            layout_approvals.setdefault("continuous_2d_approved", True)
            layout_approvals.setdefault("paginated9_approved", True)
            layout_approvals.setdefault("focus4_approved", True)
            layout_approvals.setdefault("horizontal2_approved", True)
            ctrl.patient_ui.set_gaze_selection_allowed(True)
            ctrl.patient_ui.caregiver_feedback = (
                f"Loaded {gaze_eng.active_backend} cal (RMSE={loaded_screen_cal['validation_rmse_norm']:.3f})."
            )
            cal_grade = "FRESH_CONTINUOUS"
        elif discrete_quadrant_fallback and float(loaded_screen_cal.get("quadrant_accuracy", 0.0)) >= 0.90:
            # Strictly isolate 4-quadrant approval to focus4; paginated9 requires continuous/5-zone validation
            full_2d_approved = False
            layout_approvals.setdefault("focus4_approved", True)
            layout_approvals.setdefault("paginated9_approved", False)
            layout_approvals.setdefault("horizontal2_approved", horiz_only_approved)
            if _is_layout_approved_for_ui(ctrl.patient_ui.layout_mode, layout_approvals):
                ctrl.patient_ui.set_gaze_selection_allowed(True)
                ctrl.patient_ui.caregiver_feedback = "4-TARGET DISCRETE GAZE ACTIVE (FOCUS_4; Press [C] for 9-tile 2D)."
            else:
                ctrl.patient_ui.set_gaze_selection_allowed(
                    False, f"{ctrl.patient_ui.layout_mode.upper()} needs continuous/layout calibration; [L] -> FOCUS_4"
                )
            cal_grade = "FRESH_DISCRETE_4Q"
        elif horiz_only_approved:
            layout_approvals.setdefault("horizontal2_approved", True)
            if ctrl.patient_ui.layout_mode == "horizontal2":
                ctrl.patient_ui.set_gaze_selection_allowed(True)
                ctrl.patient_ui.caregiver_feedback = (
                    f"HORIZONTAL-2 VALIDATED (acc={loaded_screen_cal.get('horizontal_accuracy', 0.0):.0%}; left/right only)."
                )
            else:
                ctrl.patient_ui.set_gaze_selection_allowed(
                    False, f"{ctrl.patient_ui.layout_mode.upper()} needs 2D cal; HORIZONTAL_2 ready [L]"
                )
            cal_grade = "HORIZONTAL_2_VALIDATED"
        else:
            discrete_quadrant_fallback = False
            ctrl.patient_ui.set_gaze_selection_allowed(
                False, f"{gaze_eng.active_backend} calibration diagnostic-only (<90%): press [C]"
            )
            cal_grade = "DIAGNOSTIC_ONLY"
    elif cam_ok:
        ctrl.patient_ui.set_gaze_selection_allowed(
            False, f"CALIBRATION REQUIRED ({cal_grade}) for {gaze_eng.active_backend}: press [C]"
        )
    if gaze_eng.fallback_active:
        fb_msg = f"FALLBACK ACTIVE -> geometric ({gaze_eng.last_error or 'neural load failed'})"
        ctrl.patient_ui.caregiver_feedback = fb_msg

    calibrating = False
    cal_stage = "FIT"
    cal_idx = 0
    cal_settle_until = 0.0
    cal_next_sample_t = 0.0
    cal_prev_vec = None
    cal_quality_reason = "CENTERED"
    cal_lighting_txt = "OK"
    cal_targeted_weak = False
    cal_custom_fit_targets: Optional[Tuple[Tuple[str, float, float], ...]] = None
    cal_wizard_summary: Optional[Dict[str, Any]] = None
    fit_yp: List[Any] = []
    fit_xy: List[Tuple[float, float]] = []
    val_yp: List[Tuple[float, float]] = []
    val_xy: List[Tuple[float, float]] = []
    cal_horiz_mode: bool = bool(getattr(args, "horizontal_calib", False))

    guided_hand_active = bool(args.guided_hand)
    guided_hand_idx = 0
    guided_hand_results: Dict[str, Dict[str, Any]] = {}
    guided_hand_samples = 0
    guided_hand_matches = 0
    guided_false_moves = 0

    fps_win: Deque[float] = deque(maxlen=30)
    last_t = time.monotonic()
    last_hand_t = -1e9
    last_eye_t = -1e9
    last_hb_t = -1e9
    last_hand_pred = None
    last_hand_conf = 0.0
    last_hand_raw = "NO_HAND"
    last_hand_rejected_reason = ""
    last_hand_handedness = "UNKNOWN"
    last_hand_handedness_conf = 0.0
    last_hand_top3: Tuple[Tuple[str, float], ...] = ()
    last_hand_landmarks = None
    last_eye_geom = None
    last_eye_txt = "UNKNOWN"
    last_gaze_txt = "UNKNOWN"
    last_raw_gaze_xy: Optional[Tuple[float, float]] = None
    last_cursor_xy: Optional[Tuple[float, float]] = None
    last_track_state = "TRACKING_LOST"
    hb_seq = 0
    step_idx = 0

    empty_polls = 0
    try:
        while args.max_frames is None or step_idx < args.max_frames:
            now_s = time.monotonic()
            dt_s = max(0.005, min(now_s - last_t, 0.25))

            frame: Optional[CameraFrame] = None
            if slot is not None:
                frame = slot.take_latest()
                if frame is None and now_s - last_t < 0.25:
                    empty_polls += 1
                    if args.max_frames is not None and empty_polls > 200:
                        break
                    time.sleep(0.005)
                    continue
                empty_polls = 0
            elif args.no_camera:
                frame = CameraFrame(
                    data=np.zeros((cam_h, cam_w, 3), dtype=np.uint8),
                    width=cam_w,
                    height=cam_h,
                    timestamp_s=now_s,
                    frame_id=step_idx + 1,
                    status=CameraStatus.OK,
                )
            step_idx += 1
            last_t = now_s
            if not args.no_camera and (frame is None or not frame.is_valid):
                last_cursor_xy = last_raw_gaze_xy = None
                last_track_state = "TRACKING_LOST"
                last_eye_geom = None
                last_hand_pred = None

            if frame is not None and frame.is_valid and not args.no_camera:
                # Run Hand landmarks/classifier on every fresh frame in MOBILITY_SIM or DIAGNOSTICS
                if (
                    ctrl.app_mode in (AppMode.MOBILITY_SIM, AppMode.DIAGNOSTICS)
                    and not ctrl.communication_only
                    and hand_ok
                    and hand_lm is not None
                    and hand_clf is not None
                ):
                    last_hand_t = now_s
                    hm = hand_lm.process_frame(frame)
                    last_hand_landmarks = hm.landmarks if hm.hand_detected else None
                    hout = hand_clf.classify(
                        hm,
                        image_width=frame.width,
                        image_height=frame.height,
                        now_s=now_s,
                    )
                    last_hand_pred = hout.prediction
                    last_hand_raw = hout.raw_label.value
                    last_hand_rejected_reason = hout.rejected_reason or ""
                    last_hand_handedness = getattr(hout, "handedness", "UNKNOWN") or "UNKNOWN"
                    last_hand_handedness_conf = float(getattr(hout, "handedness_confidence", 0.0) or 0.0)
                    last_hand_conf = float(
                        hout.top3_probabilities[0][1] if hout.top3_probabilities else hout.prediction.confidence
                    )
                    last_hand_top3 = hout.top3_probabilities

                    if guided_hand_active and ctrl.app_mode == AppMode.MOBILITY_SIM and hm.hand_detected:
                        target_cls = GUIDED_HAND_SEQUENCE[guided_hand_idx]
                        guided_hand_samples += 1
                        if hout.raw_label.value == target_cls:
                            guided_hand_matches += 1
                        if target_cls in ("open_palm", "closed_fist", "other_hand") and hout.prediction.gesture in (
                            HandGestureLabel.POINT_UP,
                            HandGestureLabel.POINT_DOWN,
                            HandGestureLabel.POINT_LEFT,
                            HandGestureLabel.POINT_RIGHT,
                        ):
                            guided_false_moves += 1
                        if guided_hand_samples >= 20:
                            guided_hand_results[target_cls] = {
                                "samples": guided_hand_samples,
                                "raw_matches": guided_hand_matches,
                                "recall": round(guided_hand_matches / float(guided_hand_samples), 3),
                            }
                            guided_hand_idx += 1
                            guided_hand_samples = 0
                            guided_hand_matches = 0
                            if guided_hand_idx >= len(GUIDED_HAND_SEQUENCE):
                                guided_hand_active = False
                                out_rep = Path("reports/live_hand_validation.json")
                                out_rep.parent.mkdir(parents=True, exist_ok=True)
                                out_rep.write_text(
                                    json.dumps(
                                        {
                                            "scope": "GENUINE_LIVE_INTERACTIVE_HAND_TEST",
                                            "classes": guided_hand_results,
                                            "false_movement_activations": guided_false_moves,
                                        },
                                        indent=2,
                                    )
                                    + "\n",
                                    encoding="utf-8",
                                )
                                print(f"[LIVE HAND TEST] Saved genuine results -> {out_rep}")

                # Run Eye/Gaze in COMMUNICATION or DIAGNOSTICS
                if (
                    ctrl.app_mode in (AppMode.COMMUNICATION, AppMode.DIAGNOSTICS)
                    and face_lm.is_initialized
                    and (now_s - last_eye_t) >= (1.0 / eye_hz)
                ):
                    last_eye_t = now_s
                    f_res = face_lm.process_frame(frame)
                    last_eye_geom = f_res.eye_geometry
                    eye_m = blink_det.update_from_face_result(f_res, now_s)
                    last_eye_txt = eye_m.state.value
                    g_out = gaze_eng.predict(
                        frame.data,
                        f_res,
                        eye_state=eye_m.state,
                        timestamp_s=now_s,
                        raw_face_landmarks=getattr(face_lm, "last_raw_landmarks", None),
                    )
                    last_gaze_txt = g_out.discrete_direction.value
                    feat_vec = extract_screen_feature_vector(f_res, g_out, include_geom_with_neural=True)
                    yp = (g_out.yaw_rad, g_out.pitch_rad) if g_out.valid and g_out.yaw_rad is not None and g_out.pitch_rad is not None else None

                    if calibrating and ctrl.app_mode == AppMode.COMMUNICATION:
                        mean_luma = float(np.mean(frame.data)) if frame.data is not None else 0.0
                        cal_lighting_txt = "LOW_LIGHT" if mean_luma < 45.0 else ("GLARE" if mean_luma > 235.0 else "GOOD")
                        active_fit_grid = (
                            HORIZONTAL_FIT_TARGETS
                            if cal_horiz_mode
                            else (cal_custom_fit_targets if (cal_targeted_weak and cal_custom_fit_targets) else fit_targets_grid)
                        )
                        active_val_grid = (
                            HORIZONTAL_VAL_TARGETS
                            if cal_horiz_mode
                            else (PAGINATED9_VALIDATION_TARGETS if ctrl.patient_ui.layout_mode == "paginated9" else INDEPENDENT_VALIDATION_TARGETS)
                        )
                        cur_list = active_fit_grid if cal_stage == "FIT" else active_val_grid
                        if cal_idx >= len(cur_list):
                            if cal_stage == "FIT":
                                cal_stage = "VAL"
                                cal_idx = 0
                                cal_settle_until = now_s + 0.95
                                cal_next_sample_t = cal_settle_until
                            else:
                                fy = np.array(fit_yp, dtype=np.float32)
                                fxy = np.array(fit_xy, dtype=np.float32)
                                vy = np.array(val_yp, dtype=np.float32)
                                vxy = np.array(val_xy, dtype=np.float32)
                                div_ok, rx, ry, cov, div_reasons = validate_calibration_diversity(
                                    fy,
                                    fxy,
                                    expected_targets_count=len(active_fit_grid),
                                    horizontal_only=cal_horiz_mode,
                                )
                                if len(fy) >= len(active_fit_grid) and div_ok:
                                    if cal_horiz_mode:
                                        cal_obj = IndependentXYRidgeCalibrator().fit(fy, fxy)
                                        cal_obj.gaze_backend = gaze_eng.active_backend
                                        h_acc, h_rmse, h_ok = evaluate_horizontal_only_reliability(cal_obj, vy, vxy)
                                        active_screen_calibrator = cal_obj
                                        discrete_quadrant_fallback = False
                                        horiz_only_approved = h_ok
                                        full_2d_approved = False
                                        layout_approvals = {
                                            "continuous_2d_approved": False,
                                            "paginated9_approved": False,
                                            "focus4_approved": False,
                                            "horizontal2_approved": h_ok,
                                            "grid9_approved": False,
                                            "recommended_layout": "horizontal2" if h_ok else "none",
                                            "weak_regions": [],
                                            "per_region_error": {},
                                        }
                                        ctrl.patient_ui.set_gaze_selection_allowed(
                                            bool(h_ok and ctrl.patient_ui.layout_mode == "horizontal2"),
                                            None if h_ok else f"Horizontal validation <90% ({h_acc:.0%}, H-RMSE={h_rmse:.3f})",
                                        )
                                        if h_ok:
                                            screen_cal_meta = _save_active_screen_cal(
                                                cal_obj,
                                                recommended_mode="HORIZONTAL_ONLY",
                                                validation_rmse_norm=h_rmse,
                                                validation_ang_deg=round(h_rmse * 25.0, 2),
                                                horizontal_only_approved=True,
                                                horizontal_accuracy=h_acc,
                                                layout_approvals_dict=layout_approvals,
                                            )
                                            cal_grade = "HORIZONTAL_2_VALIDATED"
                                            ctrl.patient_ui.caregiver_feedback = (
                                                f"HORIZONTAL-2 VALIDATED (acc={h_acc:.0%}, H-RMSE={h_rmse:.3f})."
                                            )
                                        else:
                                            cal_grade = "DIAGNOSTIC_ONLY"
                                            screen_cal_meta = _make_screen_cal_meta(
                                                recommended_mode="DIAGNOSTIC_ONLY",
                                                validation_rmse_norm=h_rmse,
                                            )
                                        cal_wizard_summary = {
                                            "verdict_title": "HORIZONTAL-2 VALIDATED" if h_ok else "HORIZONTAL VALIDATION FAILED",
                                            "verdict_color": (110, 245, 160) if h_ok else (110, 160, 255),
                                            "rmse_norm": h_rmse,
                                            "h_rmse": h_rmse,
                                            "v_rmse": 1.0,
                                            "quad_acc": 0.0,
                                            "horiz_acc": h_acc,
                                            "paginated9_acc": 0.0,
                                            "paginated9_ok": False,
                                            "focus4_ok": False,
                                            "horizontal2_ok": h_ok,
                                            "recommended_layout": "horizontal2" if h_ok else "none",
                                            "weak_regions": [],
                                            "per_region_error": {},
                                            "explanation": "Horizontal-only left/right calibration validated for all 9 scanned requests." if h_ok else "Insufficient left/right separation; improve lighting or try [M] Mouse.",
                                        }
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
                                        cal_obj = comp["calibrator_object"]
                                        v4_sum = comp.get("calibration_v4_summary", {})
                                        fit_cluster_n = len({(round(float(x), 3), round(float(y), 3)) for x, y in fxy})
                                        layout_mat = evaluate_calibration_layout_matrix(
                                            comp,
                                            cal_obj,
                                            vy,
                                            vxy,
                                            fit_points_count=fit_cluster_n,
                                        )
                                        layout_approvals = dict(layout_mat)
                                        horiz_only_approved = bool(layout_mat["horizontal2_approved"])
                                        h_acc = float(layout_mat["horizontal_accuracy"])
                                        quad_acc = float(layout_mat["quadrant_accuracy"])
                                        p9_acc = float(layout_mat["paginated9_accuracy"])
                                        rec_layout = str(layout_mat["recommended_layout"])

                                        if layout_mat["continuous_2d_approved"]:
                                            active_screen_calibrator = cal_obj
                                            discrete_quadrant_fallback = False
                                            full_2d_approved = True
                                            cal_grade = "FRESH_CONTINUOUS"
                                            ctrl.patient_ui.calibration_quality = cal_grade
                                            ctrl.patient_ui.set_experimental_grid9_calibrated(
                                                fit_cluster_n >= 9, calibration_point_count=fit_cluster_n, source="continuous_2d"
                                            )
                                            ctrl.patient_ui.set_gaze_selection_allowed(True)
                                            screen_cal_meta = _save_active_screen_cal(
                                                cal_obj,
                                                recommended_mode="CONTINUOUS_CURSOR",
                                                validation_rmse_norm=best_m.screen_rmse_norm,
                                                validation_ang_deg=best_m.estimated_angular_error_deg,
                                                discrete_fallback_enabled=False,
                                                quadrant_accuracy=quad_acc,
                                                horizontal_only_approved=horiz_only_approved,
                                                horizontal_accuracy=h_acc,
                                                calibration_v4_metrics=v4_sum,
                                                layout_approvals_dict=layout_mat,
                                            )
                                            ctrl.patient_ui.caregiver_feedback = (
                                                f"Calib OK ({sel}, RMSE={best_m.screen_rmse_norm:.3f}, V={best_m.vertical_rmse_norm:.3f})."
                                            )
                                            expl = f"All accessible layouts validated ({fit_cluster_n} fit targets, hit={best_m.selection_success_rate:.0%})."
                                        elif layout_mat["paginated9_approved"] or layout_mat["focus4_approved"] or layout_mat["horizontal2_approved"]:
                                            active_screen_calibrator = cal_obj
                                            discrete_quadrant_fallback = bool(layout_mat["discrete_quadrant_fallback"])
                                            full_2d_approved = False
                                            if layout_mat["paginated9_approved"]:
                                                cal_grade = "PAGINATED_9_VALIDATED"
                                                rec_m_save = "PAGINATED_9_VALIDATED"
                                            elif layout_mat["focus4_approved"]:
                                                cal_grade = "FRESH_DISCRETE_4Q"
                                                rec_m_save = "DISCRETE_4_QUADRANT"
                                            else:
                                                cal_grade = "HORIZONTAL_2_VALIDATED"
                                                rec_m_save = "HORIZONTAL_ONLY"
                                            ctrl.patient_ui.set_experimental_grid9_calibrated(
                                                False, calibration_point_count=4, source="layout_gated"
                                            )
                                            if _is_layout_approved_for_ui(ctrl.patient_ui.layout_mode, layout_mat):
                                                ctrl.patient_ui.set_gaze_selection_allowed(True)
                                            else:
                                                ctrl.patient_ui.set_gaze_selection_allowed(
                                                    False,
                                                    f"{ctrl.patient_ui.layout_mode.upper()} blocked (RMSE={best_m.screen_rmse_norm:.3f}); {rec_layout.upper()} ready [Enter/L]",
                                                )
                                            screen_cal_meta = _save_active_screen_cal(
                                                cal_obj,
                                                recommended_mode=rec_m_save,
                                                validation_rmse_norm=best_m.screen_rmse_norm,
                                                validation_ang_deg=best_m.estimated_angular_error_deg,
                                                discrete_fallback_enabled=discrete_quadrant_fallback,
                                                quadrant_accuracy=quad_acc,
                                                horizontal_only_approved=horiz_only_approved,
                                                horizontal_accuracy=h_acc,
                                                calibration_v4_metrics=v4_sum,
                                                layout_approvals_dict=layout_mat,
                                            )
                                            expl = f"Full 2D failed ({', '.join(best_m.failure_reasons) or 'RMSE>0.070'}), but {rec_layout.upper()} passed independent validation! Press [Enter] to switch or [T] to refine weak regions."
                                            ctrl.patient_ui.caregiver_feedback = expl[:96]
                                        else:
                                            active_screen_calibrator = cal_obj
                                            discrete_quadrant_fallback = False
                                            full_2d_approved = False
                                            cal_grade = "DIAGNOSTIC_ONLY"
                                            screen_cal_meta = _make_screen_cal_meta(
                                                recommended_mode="DIAGNOSTIC_ONLY",
                                                validation_rmse_norm=best_m.screen_rmse_norm,
                                            )
                                            ctrl.patient_ui.set_gaze_selection_allowed(
                                                False,
                                                f"DIAGNOSTIC ONLY (RMSE={best_m.screen_rmse_norm:.3f}, quad={quad_acc:.0%}<90%)",
                                            )
                                            expl = f"Weak regions ({', '.join(layout_mat['weak_regions']) or 'all'}). Try [T] Targeted Recalib, [H] Horiz-3pt, or [M] Mouse."
                                            ctrl.patient_ui.caregiver_feedback = f"CALIBRATION DIAGNOSTIC ONLY (RMSE={best_m.screen_rmse_norm:.3f}) — Press [T]/[H]/[M]."

                                        cal_wizard_summary = {
                                            "verdict_title": f"CALIBRATION VERDICT: {cal_grade}",
                                            "verdict_color": (110, 245, 160) if layout_mat["continuous_2d_approved"] else ((110, 225, 255) if rec_layout != "none" else (110, 155, 255)),
                                            "rmse_norm": best_m.screen_rmse_norm,
                                            "h_rmse": best_m.horizontal_rmse_norm,
                                            "v_rmse": best_m.vertical_rmse_norm,
                                            "quad_acc": quad_acc,
                                            "horiz_acc": h_acc,
                                            "paginated9_acc": p9_acc,
                                            "paginated9_ok": layout_mat["paginated9_approved"],
                                            "focus4_ok": layout_mat["focus4_approved"],
                                            "horizontal2_ok": layout_mat["horizontal2_approved"],
                                            "recommended_layout": rec_layout,
                                            "weak_regions": layout_mat["weak_regions"],
                                            "per_region_error": layout_mat["per_region_error"],
                                            "explanation": expl,
                                        }
                                else:
                                    active_screen_calibrator = None
                                    discrete_quadrant_fallback = False
                                    full_2d_approved = False
                                    layout_approvals = {}
                                    cal_grade = "REJECTED"
                                    screen_cal_meta = _make_screen_cal_meta(recommended_mode="UNCALIBRATED")
                                    ctrl.patient_ui.set_gaze_selection_allowed(
                                        False, f"Rejected calibration: {', '.join(div_reasons)}"
                                    )
                                    cal_wizard_summary = {
                                        "verdict_title": "CALIBRATION REJECTED (INSUFFICIENT GAZE RANGE)",
                                        "verdict_color": (95, 130, 255),
                                        "rmse_norm": 1.0,
                                        "h_rmse": 1.0,
                                        "v_rmse": 1.0,
                                        "quad_acc": 0.0,
                                        "horiz_acc": 0.0,
                                        "paginated9_acc": 0.0,
                                        "paginated9_ok": False,
                                        "focus4_ok": False,
                                        "horizontal2_ok": False,
                                        "recommended_layout": "none",
                                        "weak_regions": ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"],
                                        "per_region_error": {},
                                        "explanation": f"Rejected: {', '.join(div_reasons)}. Center camera lighting & follow each target cleanly.",
                                    }
                                    ctrl.patient_ui.caregiver_feedback = f"CALIBRATION REJECTED ({', '.join(div_reasons)}): fixate each dot."
                                calibrating = False
                                cal_targeted_weak = False
                        elif now_s >= cal_settle_until and now_s >= cal_next_sample_t and feat_vec is not None:
                            q_ok_s, q_reason, q_vec = check_sample_quality(
                                f_res.eye_geometry, eye_state=eye_m.state, prev_vec=cal_prev_vec, duplicate_eps=0.0
                            )
                            cal_quality_reason = q_reason
                            if q_ok_s:
                                cal_prev_vec = q_vec
                                cal_next_sample_t = now_s + 0.07
                                _, tx, ty = cur_list[cal_idx]
                                if cal_stage == "FIT":
                                    fit_yp.append(feat_vec)
                                    fit_xy.append((tx, ty))
                                    if sum(1 for item in fit_xy if item == (tx, ty)) >= 8:
                                        cal_idx += 1
                                        cal_settle_until = now_s + 0.95
                                        cal_next_sample_t = cal_settle_until
                                else:
                                    val_yp.append(feat_vec)
                                    val_xy.append((tx, ty))
                                    if sum(1 for item in val_xy if item == (tx, ty)) >= 6:
                                        cal_idx += 1
                                        cal_settle_until = now_s + 0.95
                                        cal_next_sample_t = cal_settle_until
                        elif feat_vec is not None:
                            _, q_reason, _ = check_sample_quality(
                                f_res.eye_geometry, eye_state=eye_m.state, prev_vec=None, duplicate_eps=0.0
                            )
                            cal_quality_reason = q_reason
                        last_cursor_xy, last_track_state = None, "CALIBRATING"
                    elif cal_wizard_summary is not None:
                        last_cursor_xy, last_track_state = None, "CALIBRATING"
                    else:
                        raw_xy = None
                        if feat_vec is not None:
                            if active_screen_calibrator is not None and len(feat_vec) == active_screen_calibrator.input_dim:
                                pred = active_screen_calibrator.predict(feat_vec[None, ...])[0]
                                raw_xy = (float(pred[0]), float(pred[1]))
                                if discrete_quadrant_fallback and ctrl.patient_ui.layout_mode == "focus4":
                                    _, raw_xy = snap_to_four_quadrant_tile(raw_xy)
                            elif yp is not None:
                                # Unmirrored camera: yaw < 0 = user left -> x < 0.5; pitch > 0 = user up -> y < 0.5
                                raw_xy = (
                                    max(0.0, min(1.0, 0.5 + float(yp[0]) / 0.16)),
                                    max(0.0, min(1.0, 0.5 - float(yp[1]) / 0.14)),
                                )
                        last_raw_gaze_xy = raw_xy
                        last_cursor_xy, last_track_state = smoother.update(
                            raw_xy,
                            face_detected=bool(f_res.face_detected),
                            eyes_open=(eye_m.state == EyeState.OPEN),
                            now_s=now_s,
                            confidence=float(getattr(last_eye_geom, "confidence", 1.0) if last_eye_geom else 1.0),
                        )
                        fixation_det.update(last_cursor_xy, tracking_state=last_track_state, now_s=now_s)

            cursor_for_ui = mouse_xy["xy"] if use_mouse else last_cursor_xy
            track_for_ui = "ACTIVE" if use_mouse else last_track_state

            t_step0 = time.perf_counter()
            decision, sim_state = ctrl.step(
                frame=frame,
                hand_prediction=last_hand_pred,
                hand_model_available=hand_ok,
                cursor_xy=cursor_for_ui,
                tracking_state=track_for_ui,
                gaze_confidence=float(last_eye_geom.confidence) if last_eye_geom is not None else 0.0,
                dt_s=dt_s,
                now_s=now_s,
                keyboard_sim_cmd=kb_cmd if use_kb_mobility else None,
                is_diagnostic_mouse=use_mouse,
            )
            step_ms = (time.perf_counter() - t_step0) * 1000.0
            fps_win.append(time.monotonic())
            fps_val = (len(fps_win) - 1) / max(1e-3, fps_win[-1] - fps_win[0]) if len(fps_win) >= 2 else 0.0

            if iot_store is not None and (now_s - last_hb_t) >= 0.30:
                last_hb_t = now_s
                hb_seq += 1
                rej_reason = last_hand_rejected_reason or (
                    decision.reason if sim_state.active_command.value == "STOP" and decision.reason else ""
                )
                iot_store.record_heartbeat(
                    {
                        "device_id": f"nrl_argus_{args.profile}",
                        "seq": hb_seq,
                        "hand_gesture": last_hand_raw,
                        "stable_gesture": last_hand_pred.gesture.value if last_hand_pred else "UNKNOWN",
                        "hand_confidence": round(float(last_hand_conf), 4),
                        "proposed_command": decision.proposed_intent.value,
                        "eye_state": last_eye_txt,
                        "gaze_direction": last_gaze_txt,
                        "safety_state": decision.state.value,
                        "simulated_direction": sim_state.active_command.value,
                        "actual_motor_command": "STOP",
                        "armed": (decision.state.value == "ARMED"),
                        "emergency_stop": (decision.state.value == "EMERGENCY_STOP"),
                        "fps": round(fps_val, 1),
                        "inference_latency_ms": round(step_ms, 2),
                        "app_mode": ctrl.app_mode.value,
                        "tracking_available": bool(cam_ok and (track_for_ui == "ACTIVE" or last_hand_landmarks is not None)),
                        "hand_tracking_available": bool(cam_ok and last_hand_landmarks is not None),
                        "safety_rejection_reason": rej_reason,
                        "active_hand_model": args.hand_model.name if hand_ok else "NONE",
                        "calibration_quality": cal_grade,
                        "calibration_mode": (screen_cal_meta.get("recommended_mode", "UNCALIBRATED") if isinstance(screen_cal_meta, dict) else "UNCALIBRATED"),
                        "hand_model_ok": hand_ok,
                        "gaze_model_ok": gaze_model_ok,
                        "gaze_backend": gaze_eng.active_backend,
                        "tracking_quality": round(float(getattr(last_eye_geom, "confidence", 0.0) if last_eye_geom else 0.0), 3),
                    },
                    now_s=now_s,
                )
                ctrl.patient_ui.poll_caregiver_feedback(now_s)
                iot_store.update_camera_health(
                    status=("OK" if cam_ok else ("DISABLED" if args.no_camera else "OFFLINE")),
                    available=bool(cam_ok),
                    detail=f"{cam_w}x{cam_h} cam={cam_idx}",
                )
                if companion_ctrl is not None:
                    c_snap = iot_store.snapshot(now_s=now_s)
                    companion_ctrl.sync_from_store_snapshot(c_snap, now_s=now_s)
                    iot_store.update_companion_status(
                        expression=companion_ctrl.expression.value,
                        message=companion_ctrl.current_message,
                        hardware_enabled=False,
                    )
                if mqtt_bridge is not None and (now_s - last_mqtt_pub_t) >= 3.0:
                    last_mqtt_pub_t = now_s
                    mqtt_bridge.publish_device_status()

            if not args.headless:
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                annotated_preview = annotate_live_webcam_preview(
                    frame.data if frame is not None else None,
                    eye_geometry=last_eye_geom,
                    hand_landmarks=last_hand_landmarks,
                    is_genuine_webcam=bool(cam_ok and not args.no_camera),
                )
                cal_overlay = None
                if calibrating:
                    cur_list = (
                        (HORIZONTAL_FIT_TARGETS if cal_horiz_mode else (cal_custom_fit_targets if (cal_targeted_weak and cal_custom_fit_targets) else fit_targets_grid))
                        if cal_stage == "FIT"
                        else (HORIZONTAL_VAL_TARGETS if cal_horiz_mode else (PAGINATED9_VALIDATION_TARGETS if ctrl.patient_ui.layout_mode == "paginated9" else INDEPENDENT_VALIDATION_TARGETS))
                    )
                    if cal_idx < len(cur_list):
                        tn, tx, ty = cur_list[cal_idx]
                        req_n = 8 if cal_stage == "FIT" else 6
                        col_xy = fit_xy if cal_stage == "FIT" else val_xy
                        samp_n = sum(1 for item in col_xy if item == (tx, ty))
                        settling_now = now_s < cal_settle_until
                        cal_overlay = {
                            "label": f"{cal_stage}: {tn} ({cal_idx + 1}/{len(cur_list)})",
                            "target_xy": (tx, ty),
                            "status_msg": f"Look at red dot ({cal_idx + 1}/{len(cur_list)}) — hold head steady",
                            "settling": settling_now,
                            "samples_collected": samp_n,
                            "samples_required": req_n,
                            "progress_frac": samp_n / float(req_n),
                            "lighting_txt": cal_lighting_txt,
                            "tracking_quality_txt": last_eye_txt if cam_ok else "NO_CAM",
                            "head_pose_txt": cal_quality_reason,
                            "phase_s": now_s,
                        }
                g_prompt = None
                if guided_hand_active and guided_hand_idx < len(GUIDED_HAND_SEQUENCE):
                    g_prompt = f"GUIDED HAND TEST ({guided_hand_idx + 1}/7): Show '{GUIDED_HAND_SEQUENCE[guided_hand_idx]}' ({guided_hand_samples}/20)"

                win_w, win_h = query_active_window_size(WINDOW_TITLE, disp_w, disp_h)
                xform = DisplayViewportTransform(disp_w, disp_h, win_w, win_h)
                canvas = render_unified_argus_frame(
                    ctrl,
                    health,
                    width=disp_w,
                    height=disp_h,
                    cursor_xy=cursor_for_ui,
                    raw_gaze_xy=last_raw_gaze_xy,
                    tracking_state=track_for_ui,
                    input_mode="MOUSE" if use_mouse else "GAZE",
                    eye_state_txt=last_eye_txt,
                    hand_label_txt=last_hand_pred.gesture.value if last_hand_pred else "NO_HAND",
                    hand_conf=last_hand_conf,
                    hand_raw_txt=last_hand_raw,
                    hand_rejected_reason=last_hand_rejected_reason,
                    hand_handedness=last_hand_handedness,
                    hand_handedness_conf=last_hand_handedness_conf,
                    kb_mobility_active=use_kb_mobility,
                    hand_top3=last_hand_top3,
                    gaze_dir_txt=last_gaze_txt,
                    fps=fps_val,
                    latency_ms=step_ms,
                    rss_mb=rss_mb,
                    camera_preview=annotated_preview,
                    demo_banner=DEMO_LABEL if args.demo else None,
                    calib_overlay_prompt=cal_overlay,
                    calib_wizard_summary=cal_wizard_summary,
                    guided_hand_prompt=g_prompt,
                    viewport_transform=xform,
                )
                cv2.imshow(WINDOW_TITLE, canvas)
                key = cv2.waitKey(1)
                if is_exit_key(key) and key != 27:
                    break
                k_low = key & 0xFF
                if cal_wizard_summary is not None:
                    if k_low in (10, 13, ord(" ")):
                        rec_l = str(cal_wizard_summary.get("recommended_layout", "none"))
                        if rec_l != "none" and not _is_layout_approved_for_ui(ctrl.patient_ui.layout_mode, layout_approvals):
                            ctrl.patient_ui.set_layout_mode(rec_l)
                        if _is_layout_approved_for_ui(ctrl.patient_ui.layout_mode, layout_approvals):
                            ctrl.patient_ui.set_gaze_selection_allowed(True)
                            ctrl.patient_ui.caregiver_feedback = f"{ctrl.patient_ui.layout_mode.upper()} active — Gaze Ready"
                        cal_wizard_summary = None
                    elif k_low == ord("t") and cam_ok and not args.no_camera:
                        w_regs = list(cal_wizard_summary.get("weak_regions") or [])
                        cal_custom_fit_targets = select_weak_region_recalibration_targets(w_regs)
                        cal_targeted_weak = True
                        cal_horiz_mode = False
                        cal_wizard_summary = None
                        calibrating = True
                        cal_stage = "FIT"
                        cal_idx = 0
                        cal_settle_until = time.monotonic() + 0.95
                        cal_next_sample_t = cal_settle_until
                        cal_prev_vec = None
                        val_yp.clear(); val_xy.clear()
                    elif k_low == ord("h") and cam_ok and not args.no_camera:
                        cal_wizard_summary = None
                        cal_targeted_weak = False
                        cal_custom_fit_targets = None
                        cal_horiz_mode = True
                        calibrating = True
                        cal_stage = "FIT"
                        cal_idx = 0
                        cal_settle_until = time.monotonic() + 0.95
                        cal_next_sample_t = cal_settle_until
                        cal_prev_vec = None
                        fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                    elif k_low == ord("c") and cam_ok and not args.no_camera:
                        cal_wizard_summary = None
                        cal_targeted_weak = False
                        cal_custom_fit_targets = None
                        cal_horiz_mode = bool(getattr(args, "horizontal_calib", False) or ctrl.patient_ui.layout_mode == "horizontal2")
                        fit_targets_grid = get_screen_calibration_targets(args.calib_points, randomize=True)
                        calibrating = True
                        cal_stage = "FIT"
                        cal_idx = 0
                        cal_settle_until = time.monotonic() + 0.95
                        cal_next_sample_t = cal_settle_until
                        cal_prev_vec = None
                        fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                    elif k_low == ord("m"):
                        cal_wizard_summary = None
                        use_mouse = True
                    elif k_low == 27:
                        cal_wizard_summary = None
                    continue
                if k_low == 9:  # Tab cycles tabs
                    order = [AppMode.COMMUNICATION, AppMode.MOBILITY_SIM, AppMode.DIAGNOSTICS]
                    nxt = order[(order.index(ctrl.app_mode) + 1) % len(order)]
                    if not _switch_app_mode(nxt):
                        _switch_app_mode(AppMode.DIAGNOSTICS)
                elif k_low == ord("m"):
                    use_mouse = not use_mouse
                elif k_low == ord("b") and ctrl.app_mode == AppMode.MOBILITY_SIM:
                    use_kb_mobility = not use_kb_mobility
                    kb_cmd = None
                    if hand_clf is not None:
                        hand_clf.reset_temporal_state()
                elif k_low == ord("u"):
                    ctrl.patient_ui.set_simple_mode(not ctrl.patient_ui.simple_mode)
                elif k_low == ord("l") and ctrl.app_mode == AppMode.COMMUNICATION:
                    if intel_demo:
                        nxt_l = ctrl.patient_ui.set_layout_mode(
                            "horizontal2" if ctrl.patient_ui.layout_mode == "focus4" else "focus4"
                        )
                    else:
                        nxt_l = ctrl.patient_ui.cycle_layout_mode(include_experimental=True)
                    if nxt_l == "grid9" and (not ctrl.patient_ui.is_grid9_gaze_ready()):
                        ctrl.patient_ui.set_gaze_selection_allowed(
                            False, "Experimental GRID9 requires >=9pt continuous calibration (4-quadrant never unlocks)"
                        )
                    elif active_screen_calibrator is not None:
                        if _is_layout_approved_for_ui(nxt_l, layout_approvals) or full_2d_approved or (nxt_l == "horizontal2" and horiz_only_approved):
                            ctrl.patient_ui.set_gaze_selection_allowed(True)
                            ctrl.patient_ui.caregiver_feedback = f"Layout -> {nxt_l.upper()} (validated)"
                        else:
                            ctrl.patient_ui.set_gaze_selection_allowed(
                                False, f"Layout {nxt_l.upper()} requires layout/2D calibration [C]"
                            )
                    else:
                        ctrl.patient_ui.caregiver_feedback = f"Layout switched -> {nxt_l.upper()}"
                elif k_low == ord("h") and ctrl.app_mode == AppMode.COMMUNICATION and cam_ok and not args.no_camera:
                    _switch_app_mode(AppMode.COMMUNICATION)
                    cal_horiz_mode = True
                    cal_targeted_weak = False
                    cal_custom_fit_targets = None
                    cal_wizard_summary = None
                    calibrating = True
                    cal_stage = "FIT"
                    cal_idx = 0
                    cal_settle_until = time.monotonic() + 0.95
                    cal_next_sample_t = cal_settle_until
                    cal_prev_vec = None
                    fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                elif k_low == ord("n") and ctrl.app_mode == AppMode.COMMUNICATION and ctrl.patient_ui.layout_mode in ("horizontal2", "paginated9"):
                    pg = ctrl.patient_ui.next_horizontal_page()
                    ctrl.patient_ui.caregiver_feedback = f"Page -> {pg + 1}"
                elif k_low == ord("p") and ctrl.app_mode == AppMode.COMMUNICATION and ctrl.patient_ui.layout_mode in ("horizontal2", "paginated9"):
                    auto_s = ctrl.patient_ui.toggle_auto_scan()
                    ctrl.patient_ui.caregiver_feedback = f"Auto-scan={'ON' if auto_s else 'PAUSED'}"
                elif k_low == ord("z") and ctrl.app_mode == AppMode.COMMUNICATION and not intel_demo:
                    ctrl.patient_ui.toggle_rest_eyes(source="keyboard")
                elif k_low == ord(" ") and ctrl.app_mode == AppMode.COMMUNICATION and ctrl.patient_ui.rest_eyes_mode:
                    ctrl.patient_ui.exit_rest_eyes(trigger="non_gaze_user", source="spacebar")
                elif k_low == ord("d") and ctrl.app_mode == AppMode.COMMUNICATION:
                    dw_p = ctrl.patient_ui.cycle_dwell_preset()
                    ctrl.patient_ui.caregiver_feedback = f"Dwell preset -> {dw_p:.1f}s"
                elif k_low == ord("t") and ctrl.app_mode == AppMode.COMMUNICATION:
                    th = ctrl.patient_ui.toggle_theme()
                    ctrl.patient_ui.caregiver_feedback = f"Theme -> {th}"
                elif k_low == ord("i") and ctrl.app_mode == AppMode.COMMUNICATION:
                    pip_on = ctrl.patient_ui.toggle_pip()
                    ctrl.patient_ui.caregiver_feedback = f"Webcam PiP -> {'ON' if pip_on else 'OFF'}"
                elif k_low == ord("[") and ctrl.app_mode == AppMode.COMMUNICATION:
                    dw = ctrl.patient_ui.adjust_dwell(-0.2)
                    ctrl.patient_ui.caregiver_feedback = f"Dwell duration -> {dw:.1f}s"
                elif k_low == ord("]") and ctrl.app_mode == AppMode.COMMUNICATION:
                    dw = ctrl.patient_ui.adjust_dwell(0.2)
                    ctrl.patient_ui.caregiver_feedback = f"Dwell duration -> {dw:.1f}s"
                elif k_low == ord("c") and cam_ok and not args.no_camera:
                    _switch_app_mode(AppMode.COMMUNICATION)
                    cal_horiz_mode = bool(getattr(args, "horizontal_calib", False) or ctrl.patient_ui.layout_mode == "horizontal2")
                    cal_targeted_weak = False
                    cal_custom_fit_targets = None
                    cal_wizard_summary = None
                    fit_targets_grid = get_screen_calibration_targets(args.calib_points, randomize=True)
                    calibrating = True
                    cal_stage = "FIT"
                    cal_idx = 0
                    cal_settle_until = time.monotonic() + 0.95
                    cal_next_sample_t = cal_settle_until
                    cal_prev_vec = None
                    fit_yp.clear(); fit_xy.clear(); val_yp.clear(); val_xy.clear()
                elif k_low == ord("g") and not ctrl.communication_only:
                    _switch_app_mode(AppMode.MOBILITY_SIM)
                    guided_hand_active = not guided_hand_active
                    guided_hand_idx = 0; guided_hand_samples = 0; guided_hand_matches = 0; guided_false_moves = 0
                    guided_hand_results.clear()
                elif k_low == ord("k"):
                    if ctrl.state_machine.state.name == "ARMED":
                        ctrl.disarm_mobility()
                    else:
                        ctrl.arm_mobility()
                elif k_low == ord("e"):
                    ctrl.trigger_emergency_stop("keyboard_estop")
                elif k_low == ord("r"):
                    kb_cmd = None
                    if hand_clf is not None:
                        hand_clf.reset_temporal_state()
                    ctrl.reset_emergency_stop()
                    if ctrl.state_machine.state.name == "FAULT":
                        ctrl.state_machine.clear_fault()
                    ctrl.simulator.reset_pose()
                elif k_low == ord(" ") and ctrl.app_mode == AppMode.MOBILITY_SIM and use_kb_mobility:
                    kb_cmd = WheelchairCommand.STOP
                elif k_low == ord("w") and ctrl.app_mode == AppMode.MOBILITY_SIM and use_kb_mobility:
                    kb_cmd = WheelchairCommand.FORWARD
                elif k_low == ord("s") and ctrl.app_mode == AppMode.MOBILITY_SIM and use_kb_mobility:
                    kb_cmd = WheelchairCommand.BACKWARD
                elif k_low == ord("a") and ctrl.app_mode == AppMode.MOBILITY_SIM and use_kb_mobility:
                    kb_cmd = WheelchairCommand.LEFT
                elif k_low == ord("d") and ctrl.app_mode == AppMode.MOBILITY_SIM and use_kb_mobility:
                    kb_cmd = WheelchairCommand.RIGHT
                elif ord("1") <= k_low <= ord("9") and ctrl.app_mode == AppMode.COMMUNICATION:
                    idx_btn = k_low - ord("1")
                    if idx_btn < len(ctrl.patient_ui.buttons):
                        ctrl.patient_ui.trigger_button(ctrl.patient_ui.buttons[idx_btn].label)
                elif k_low in (10, 13) and ctrl.patient_ui.pending_confirmation is not None:
                    ctrl.patient_ui.trigger_button(ctrl.patient_ui.pending_confirmation)
                elif k_low == 27:
                    if calibrating:
                        calibrating = False
                    elif ctrl.patient_ui.pending_confirmation is not None:
                        ctrl.patient_ui.cancel_pending()
                    else:
                        break
            else:
                time.sleep(0.01)
    finally:
        ctrl.shutdown()
        if mqtt_bridge is not None:
            mqtt_bridge.stop()
        if slot is not None:
            slot.stop()
        if camera is not None:
            camera.release()
        if hand_lm is not None:
            hand_lm.close()
        if face_lm.is_initialized:
            face_lm.close()
        if dash_srv is not None:
            dash_srv.stop()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main() -> int:
    args = parse_args()
    if args.prompt_auth_token:
        if not args.lan or args.auth_token or not sys.stdin.isatty():
            print("[ERROR] Private token entry requires --lan and an interactive terminal.", file=sys.stderr)
            return 2
        args.auth_token = getpass.getpass("Caregiver demo token (16+ characters, hidden): ").strip()
        if len(args.auth_token) < 16:
            print("[ERROR] Enter a private token of at least 16 characters.", file=sys.stderr)
            return 2
    return run_argus(args)


if __name__ == "__main__":
    raise SystemExit(main())
