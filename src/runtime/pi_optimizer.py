"""Raspberry Pi / bounded-CPU optimization & FP32-vs-INT8 parity profiler."""

from pathlib import Path
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from src.hand.model import (
    DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    HandGestureMLP,
    HandModelConfig,
    load_hand_checkpoint,
)
from src.runtime.core_runtime import get_process_rss_mb
from src.runtime.pi_runtime import configure_bounded_cpu_threads


def benchmark_hand_v2_fp32_vs_int8(
    checkpoint_path: Path = DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    *,
    warmup_iters: int = 20,
    bench_iters: int = 120,
    threads: int = 2,
    seed: int = 11,
) -> Dict[str, Any]:
    """Compare Hand V2 FP32 vs dynamic INT8 linear quantization on bounded CPU threads."""
    configure_bounded_cpu_threads(threads)
    rss_before = get_process_rss_mb()

    if checkpoint_path.is_file():
        fp32_model, _ = load_hand_checkpoint(checkpoint_path)
        in_dim = int(fp32_model.config.input_dim)
        source = str(checkpoint_path)
    else:
        in_dim = 104
        fp32_model = HandGestureMLP(HandModelConfig(input_dim=in_dim, hidden_dims=(192, 96)))
        source = "untrained_architecture_fallback"

    fp32_model.eval()
    int8_model = torch.ao.quantization.quantize_dynamic(fp32_model, {nn.Linear}, dtype=torch.qint8)
    int8_model.eval()

    rng = np.random.default_rng(seed)
    probes = torch.from_numpy(rng.normal(0.0, 0.35, size=(64, in_dim)).astype(np.float32))
    single = probes[:1]

    with torch.no_grad():
        for _ in range(max(1, int(warmup_iters))):
            _ = fp32_model(single)
            _ = int8_model(single)

        t0 = time.perf_counter()
        for _ in range(max(1, int(bench_iters))):
            _ = fp32_model(single)
        fp32_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(bench_iters))

        t1 = time.perf_counter()
        for _ in range(max(1, int(bench_iters))):
            _ = int8_model(single)
        int8_ms = (time.perf_counter() - t1) * 1000.0 / max(1, int(bench_iters))

        p_fp32 = fp32_model(probes)
        p_int8 = int8_model(probes)
        max_logit_diff = float((p_fp32 - p_int8).abs().max().item())
        mean_logit_diff = float((p_fp32 - p_int8).abs().mean().item())
        argmax_agree = float((p_fp32.argmax(dim=1) == p_int8.argmax(dim=1)).float().mean().item())

    rss_after = get_process_rss_mb()
    fp32_kb = round(sum(t.numel() * t.element_size() for t in fp32_model.state_dict().values()) / 1024.0, 2)
    param_count = int(sum(p.numel() for p in fp32_model.parameters()))
    return {
        "measurement_scope": "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI",
        "checkpoint_source": source,
        "threads": int(threads),
        "param_count": param_count,
        "fp32_tensor_kb": fp32_kb,
        "fp32_cpu_ms": round(fp32_ms, 4),
        "int8_cpu_ms": round(int8_ms, 4),
        "argmax_agreement": round(argmax_agree, 4),
        "mean_logit_abs_diff": round(mean_logit_diff, 6),
        "max_logit_abs_diff": round(max_logit_diff, 6),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_growth_mb": round(max(0.0, rss_after - rss_before), 3),
    }


def benchmark_gazenet_v3_int8_summary(checkpoint_path: Optional[Path] = None, *, threads: int = 2) -> Dict[str, Any]:
    """Run bounded FP32 vs dynamic INT8 CPU parity for experimental GazeNet V3."""
    from src.gaze.gaze_net_v3 import ARGUSGazeNetV3, ARGUSGazeNetV3Config, benchmark_v3_fp32_vs_int8_and_onnx

    configure_bounded_cpu_threads(threads)
    model = ARGUSGazeNetV3(ARGUSGazeNetV3Config())
    if checkpoint_path is not None and checkpoint_path.is_file():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload)
        if isinstance(state, dict):
            model.load_state_dict(state)
    res = benchmark_v3_fp32_vs_int8_and_onnx(model, n_iters=20)
    res["measurement_scope"] = "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI"
    res["threads"] = int(threads)
    return res


def create_onnx_cpu_session(
    onnx_path: Path,
    *,
    intra_op_threads: int = 2,
    inter_op_threads: int = 1,
    warmup_iters: int = 3,
    warmup_inputs: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Prepare bounded-thread ONNX Runtime CPUExecutionProvider session with optional warm-up."""
    p = Path(onnx_path)
    if not p.is_file():
        return {"ready": False, "onnx_path": str(p), "error": f"ONNX file not found: {p}"}
    try:
        import onnxruntime as ort
    except ImportError:
        return {
            "ready": False,
            "onnxruntime_installed": False,
            "onnx_path": str(p),
            "error": "onnxruntime package not installed in current environment",
        }

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_op_threads))
    opts.inter_op_num_threads = max(1, int(inter_op_threads))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
    warmup_ms = None
    if warmup_inputs:
        t0 = time.perf_counter()
        for _ in range(max(1, int(warmup_iters))):
            sess.run(None, warmup_inputs)
        warmup_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, int(warmup_iters)), 3)
    return {
        "ready": True,
        "onnxruntime_installed": True,
        "onnx_path": str(p),
        "intra_op_threads": opts.intra_op_num_threads,
        "inter_op_threads": opts.inter_op_num_threads,
        "warmup_avg_ms": warmup_ms,
        "session": sess,
    }


def benchmark_gazenet_stage_b_fp32_vs_int8(
    checkpoint_path: Path = Path("models/gaze_net_exp/stage_b_15000/argus_gazenet_stage_b_ds_cnn.pt"),
    *,
    warmup_iters: int = 5,
    bench_iters: int = 20,
    threads: int = 2,
    max_mean_parity_deg: float = 1.0,
) -> Dict[str, Any]:
    """Compare Stage B DS-CNN FP32 vs dynamic INT8 Linear quantization with numerical promotion gate."""
    from src.gaze.gaze_net import ARGUSGazeNet, ARGUSGazeNetConfig, angular_error_deg, load_gazenet_checkpoint

    configure_bounded_cpu_threads(threads)
    p = Path(checkpoint_path)
    if p.is_file():
        fp32_model, _ = load_gazenet_checkpoint(p)
        src = str(p)
    else:
        fp32_model = ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn"))
        src = "untrained_architecture_fallback"
    fp32_model.eval()
    int8_model = torch.ao.quantization.quantize_dynamic(fp32_model, {nn.Linear}, dtype=torch.qint8).eval()

    rng = np.random.default_rng(19)
    le = torch.from_numpy(rng.normal(0.0, 0.8, size=(8, 3, 64, 96)).astype(np.float32))
    re = torch.from_numpy(rng.normal(0.0, 0.8, size=(8, 3, 64, 96)).astype(np.float32))
    fg = torch.from_numpy(rng.normal(0.0, 0.2, size=(8, 8)).astype(np.float32))
    le1, re1, fg1 = le[:1], re[:1], fg[:1]

    with torch.no_grad():
        for _ in range(max(1, int(warmup_iters))):
            _ = fp32_model(le1, re1, fg1)
            _ = int8_model(le1, re1, fg1)
        t0 = time.perf_counter()
        for _ in range(max(1, int(bench_iters))):
            _ = fp32_model(le1, re1, fg1)
        fp32_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(bench_iters))
        t1 = time.perf_counter()
        for _ in range(max(1, int(bench_iters))):
            _ = int8_model(le1, re1, fg1)
        int8_ms = (time.perf_counter() - t1) * 1000.0 / max(1, int(bench_iters))

        p_fp32 = fp32_model(le, re, fg)
        p_int8 = int8_model(le, re, fg)
        ang_diff = angular_error_deg(p_fp32, p_int8)
        mean_deg = float(ang_diff.mean().item())
        max_deg = float(ang_diff.max().item())

    return {
        "measurement_scope": "LAPTOP_CPU_ESTIMATE_NOT_ARM64_PI",
        "checkpoint_source": src,
        "threads": int(threads),
        "fp32_cpu_ms": round(fp32_ms, 3),
        "int8_cpu_ms": round(int8_ms, 3),
        "mean_angular_parity_deg": round(mean_deg, 5),
        "max_angular_parity_deg": round(max_deg, 5),
        "numerical_parity_passed": bool(mean_deg <= max_mean_parity_deg),
        "promoted_as_default": False,
    }
