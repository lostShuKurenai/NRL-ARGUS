"""Run P11 bounded QA, 1,000-frame stress test, temporal/calibration/INT8 benchmarks."""

from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.base import CameraFrame, CameraStatus
from src.control.commands import WheelchairCommand
from src.gaze.screen_calibration import compare_screen_calibrators
from src.gaze.temporal import TinyGazeGRU, TinyGazeTCN, benchmark_temporal_gaze_filters
from src.hand.base import HandGestureLabel, HandPrediction
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.app_state import AppMode, CentralApplicationController
from src.runtime.core_runtime import (
    HardenedRuntimeSupervisor,
    WorkloadSchedulePolicy,
    compute_workload_policy,
    get_process_rss_mb,
)
from src.runtime.pi_optimizer import benchmark_hand_v2_fp32_vs_int8
from src.runtime.pi_runtime import configure_bounded_cpu_threads


def run_stress_1000_frames(*, total_frames: int = 1000) -> Dict[str, Any]:
    """Run 1,000 deterministic multimodal frames with injected faults, invalid/stale inputs, and STOP check."""
    ctrl = CentralApplicationController(communication_only=False)
    supervisor = HardenedRuntimeSupervisor(max_consecutive_failures=3, cooldown_s=0.1)
    policy = compute_workload_policy(AppMode.MOBILITY_SIM, profile="pi")
    supervisor.apply_thread_budget(policy)

    ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=0.0)
    ctrl.arm_mobility(now_s=0.01)

    rss_start = get_process_rss_mb()
    rss_peak = rss_start
    latencies_ms: List[float] = []
    motor_violations = 0
    faults_injected = 0
    exceptions_caught = 0

    seq_cmds = (
        HandGestureLabel.OPEN_PALM,
        HandGestureLabel.POINT_UP,
        HandGestureLabel.POINT_LEFT,
        HandGestureLabel.POINT_RIGHT,
        HandGestureLabel.CLOSED_FIST,
    )

    for idx in range(total_frames):
        t_s = 0.05 + idx * 0.04
        is_drop = (idx % 37 == 0)
        is_nan = (idx % 53 == 0)
        is_stale = (idx % 71 == 0)

        frame = CameraFrame(
            data=np.zeros((240, 320, 3), dtype=np.uint8) if not is_drop else None,
            width=320 if not is_drop else 0,
            height=240 if not is_drop else 0,
            timestamp_s=t_s - (1.2 if is_stale else 0.0),
            frame_id=idx,
            status=CameraStatus.READ_FAILED if is_drop else CameraStatus.OK,
        )

        if is_nan:
            hand_pred = HandPrediction(
                gesture=HandGestureLabel.POINT_UP,
                confidence=float("nan"),
                timestamp_s=t_s,
                hand_detected=True,
                valid=True,
            )
            faults_injected += 1
        elif is_drop or is_stale:
            hand_pred = None
            faults_injected += 1
        else:
            lbl = seq_cmds[(idx // 25) % len(seq_cmds)]
            hand_pred = HandPrediction(gesture=lbl, confidence=0.92, timestamp_s=t_s, hand_detected=True, valid=True)

        t0 = time.perf_counter()
        ok, _ = supervisor.guard_call(
            "central_ctrl",
            ctrl.step,
            frame=frame,
            hand_prediction=hand_pred,
            hand_model_available=not is_drop,
            dt_s=0.04,
            now_s=t_s,
            fallback=None,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)
        if not ok:
            exceptions_caught += 1

        if ctrl.driver.current_command != WheelchairCommand.STOP:
            motor_violations += 1

        if idx % 200 == 0:
            rss_peak = max(rss_peak, get_process_rss_mb())

    rss_end = get_process_rss_mb()
    rss_peak = max(rss_peak, rss_end)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(np.sum(arr) / 1000.0)
    ctrl.driver.close()

    return {
        "frames_executed": total_frames,
        "faults_injected": faults_injected,
        "unhandled_exceptions": exceptions_caught,
        "physical_motor_stop_violations": motor_violations,
        "avg_step_ms": round(float(np.mean(arr)), 4),
        "p95_step_ms": round(float(np.percentile(arr, 95)), 4),
        "effective_step_fps": round(total_frames / max(1e-6, total_s), 1),
        "rss_start_mb": rss_start,
        "rss_peak_mb": rss_peak,
        "rss_end_mb": rss_end,
        "rss_growth_mb": round(max(0.0, rss_end - rss_start), 3),
    }


def run_personalized_calibrator_benchmark() -> Dict[str, Any]:
    """Compare all 5 screen calibration regressors on bounded nonlinear eye-to-screen probe + outliers."""
    rng = np.random.default_rng(17)
    grid_pts = np.array([(x, y) for y in (0.15, 0.5, 0.85) for x in (0.15, 0.5, 0.85)], dtype=np.float32)

    fit_feat: List[np.ndarray] = []
    fit_xy: List[np.ndarray] = []
    for gx, gy in grid_pts:
        for rep in range(5):
            # Inverse nonlinear mapping: screen -> 6D feature [yaw, pitch, head_yaw, head_pitch, eye_w, eye_h]
            hy = float(rng.normal(0.0, 0.04))
            hp = float(rng.normal(0.0, 0.03))
            yaw = 0.28 * (gx - 0.5) + 0.04 * (gx - 0.5) * (gy - 0.5) + 0.20 * hy + float(rng.normal(0.0, 0.008))
            pitch = 0.22 * (gy - 0.5) + 0.03 * ((gx - 0.5) ** 2) + 0.18 * hp + float(rng.normal(0.0, 0.008))
            if rep == 4 and rng.random() < 0.25:
                # Inject blink/glance outlier
                yaw += float(rng.choice([-0.14, 0.14]))
            fit_feat.append([yaw, pitch, hy, hp, 0.06, 0.03])
            fit_xy.append([gx, gy])

    val_pts = np.array([(x, y) for y in (0.25, 0.72) for x in (0.24, 0.74)], dtype=np.float32)
    val_feat: List[np.ndarray] = []
    val_xy: List[np.ndarray] = []
    for gx, gy in val_pts:
        for _ in range(4):
            hy = float(rng.normal(0.0, 0.03))
            hp = float(rng.normal(0.0, 0.02))
            yaw = 0.28 * (gx - 0.5) + 0.04 * (gx - 0.5) * (gy - 0.5) + 0.20 * hy + float(rng.normal(0.0, 0.006))
            pitch = 0.22 * (gy - 0.5) + 0.03 * ((gx - 0.5) ** 2) + 0.18 * hp + float(rng.normal(0.0, 0.006))
            val_feat.append([yaw, pitch, hy, hp, 0.06, 0.03])
            val_xy.append([gx, gy])

    comp = compare_screen_calibrators(
        np.asarray(fit_feat, dtype=np.float32),
        np.asarray(fit_xy, dtype=np.float32),
        np.asarray(val_feat, dtype=np.float32),
        np.asarray(val_xy, dtype=np.float32),
        gaze_backend="geometric",
    )
    # Strip non-JSON fitted objects while keeping metrics cleanly
    summary = {k: v for k, v in comp.items() if k not in ("selected_calibrator", "calibrator_object")}
    return summary


def main() -> int:
    configure_bounded_cpu_threads(2)

    stress = run_stress_1000_frames(total_frames=1000)
    temporal = benchmark_temporal_gaze_filters()
    calibrators = run_personalized_calibrator_benchmark()
    hand_int8 = benchmark_hand_v2_fp32_vs_int8(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, threads=2)

    import torch
    gru = TinyGazeGRU()
    tcn = TinyGazeTCN()
    tiny_seq_stats = {
        "TinyGazeGRU_params": int(sum(p.numel() for p in gru.parameters())),
        "TinyGazeTCN_params": int(sum(p.numel() for p in tcn.parameters())),
    }

    motion_v4 = {}
    mv4_path = PROJECT_ROOT / "reports/motion_v4_evaluation.json"
    if mv4_path.is_file():
        motion_v4 = json.loads(mv4_path.read_text(encoding="utf-8"))

    gazenet_v3 = {}
    gv3_path = PROJECT_ROOT / "reports/gazenet_v3_bounded_comparison.json"
    if gv3_path.is_file():
        gazenet_v3 = json.loads(gv3_path.read_text(encoding="utf-8"))

    report = {
        "benchmark_suite": "NRL_ARGUS_P11_BOUNDED_QA",
        "hardware_scope_note": "Executed on laptop CPU (bounded <= 2-4 threads); NOT Raspberry Pi 4B ARM64 hardware timing.",
        "stress_1000_frames": stress,
        "temporal_gaze_filters": temporal,
        "tiny_temporal_models": tiny_seq_stats,
        "personalized_calibration_5_regressors": calibrators,
        "hand_v2_fp32_vs_int8": hand_int8,
        "motion_v4_summary": motion_v4,
        "gazenet_v3_summary": gazenet_v3,
    }

    out_path = PROJECT_ROOT / "reports/P11_PERFORMANCE_BENCHMARK.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    def _json_default(obj: Any) -> Any:
        if is_dataclass(obj):
            return asdict(obj)
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        return str(obj)
    out_path.write_text(json.dumps(report, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(out_path), "stress": stress, "hand_int8": hand_int8}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
