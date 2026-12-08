"""Generate P12 model integration & bounded performance benchmark reports (no Pi fabrication)."""

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import platform
import sys
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_motion_v4 import benchmark_motion_v4_transition_latency
from scripts.run_p11_benchmark_and_qa import run_personalized_calibrator_benchmark, run_stress_1000_frames
from src.gaze.model_registry import GazeModelRegistry
from src.gaze.screen_calibration import compare_screen_calibrators
from src.gaze.temporal import benchmark_temporal_gaze_filters
from src.gaze.vision_v2 import evaluate_hybrid_gaze_development_probe
from src.hand.dataset import DEFAULT_RAW_DATA_DIR, load_raw_sessions
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.pi_optimizer import (
    benchmark_gazenet_stage_b_fp32_vs_int8,
    benchmark_hand_v2_fp32_vs_int8,
    create_onnx_cpu_session,
)
from src.runtime.pi_runtime import configure_bounded_cpu_threads


def main() -> int:
    configure_bounded_cpu_threads(2)

    # 1. Model integration & registry audit
    reg = GazeModelRegistry()
    reg.save()
    reg_audit = reg.audit_all()
    onnx_status = {
        k: v
        for k, v in create_onnx_cpu_session(Path("models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx")).items()
        if k != "session"
    }
    hybrid_probe = evaluate_hybrid_gaze_development_probe()
    stage_b_int8 = benchmark_gazenet_stage_b_fp32_vs_int8(threads=2)

    recs, _ = load_raw_sessions(DEFAULT_RAW_DATA_DIR)
    s06 = [r for r in recs if r.session_id == "20261206_s06"]
    motion_v4_lat = benchmark_motion_v4_transition_latency(s06)

    integration_report: Dict[str, Any] = {
        "report_name": "NRL_ARGUS_P12_MODEL_INTEGRATION_REPORT",
        "host_platform": platform.platform(),
        "is_raspberry_pi_arm64": platform.machine() in ("aarch64", "arm64"),
        "registry_audit": reg_audit,
        "onnx_runtime_probe": onnx_status,
        "stage_b_gazenet_fp32_vs_int8": stage_b_int8,
        "hybrid_gaze_development_probe": hybrid_probe,
        "motion_v4_transition_latency": motion_v4_lat,
        "physical_motor_invariant": "STOP",
    }
    int_path = PROJECT_ROOT / "reports/P12_MODEL_INTEGRATION_REPORT.json"
    int_path.write_text(json.dumps(integration_report, indent=2) + "\n", encoding="utf-8")

    # 2. Bounded P12 performance benchmark
    stress = run_stress_1000_frames(total_frames=1000)
    temporal = benchmark_temporal_gaze_filters()
    calib_5_reg = run_personalized_calibrator_benchmark()

    # Verify small-data MLP guard (5/9-pt) vs full 16/25-pt data
    rng = np.random.default_rng(12)
    f9 = rng.normal(0.0, 0.2, size=(18, 2)).astype(np.float32)
    y9 = np.clip(0.5 + 1.4 * f9, 0.1, 0.9).astype(np.float32)
    comp9 = compare_screen_calibrators(f9, y9, f9[:4], y9[:4], filter_outliers=False)

    hand_int8 = benchmark_hand_v2_fp32_vs_int8(DEFAULT_V2_SELECTED_CHECKPOINT_PATH, threads=2)

    perf_report: Dict[str, Any] = {
        "benchmark_suite": "NRL_ARGUS_P12_PERFORMANCE_BENCHMARK",
        "hardware_scope_note": "Measured on development laptop CPU (bounded 2 threads); NOT Raspberry Pi 4B ARM64 hardware timing.",
        "stress_1000_frames": stress,
        "temporal_gaze_filters_7_metrics": temporal,
        "personalized_calibration_5_regressors": calib_5_reg,
        "small_calibration_mlp_guard_verified": bool(comp9["learned_mlp_skipped"]),
        "hand_v2_fp32_vs_int8": hand_int8,
        "stage_b_gazenet_fp32_vs_int8": stage_b_int8,
        "hybrid_gaze_development_probe": hybrid_probe,
        "motion_v4_transition_latency": motion_v4_lat,
    }

    def _json_default(obj: Any) -> Any:
        if is_dataclass(obj):
            return asdict(obj)
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        return str(obj)

    perf_path = PROJECT_ROOT / "reports/P12_PERFORMANCE_BENCHMARK.json"
    perf_path.write_text(json.dumps(perf_report, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(json.dumps({"integration_report": str(int_path), "performance_benchmark": str(perf_path), "stress": stress}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
