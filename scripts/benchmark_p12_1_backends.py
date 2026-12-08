"""Controlled Ryzen 5 5500U CPU benchmark for P12.1 imported GazeNet backends."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import OpenCVCamera
from src.eye import DEFAULT_FACE_MODEL_PATH, EyeState, FaceLandmarkerConfig, MediaPipeFaceLandmarker
from src.gaze import GazeInferenceConfig, GazeInferenceEngine
from src.gaze.datasets import EYE_CROP_HEIGHT, EYE_CROP_WIDTH, FACE_GEOM_DIM
from src.gaze.gaze_net import load_gazenet_checkpoint
from src.gaze.importer import resolve_onnx_gazenet_io_names
from src.runtime import LatestFrameSlot, configure_bounded_cpu_threads

BENCH_BACKENDS = (
    "gazenet_ds_cnn_full",
    "gazenet_ds_cnn_onnx",
    "gazenet_mobilenetv3_full",
    "gazenet_mobilenetv3_onnx",
    "hybrid_gaze_v2",
)


def _read_proc_mem_mb() -> Dict[str, float]:
    out = {"rss_mb": 0.0, "peak_rss_mb": 0.0}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                out["rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
            elif line.startswith("VmHWM:"):
                out["peak_rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return out


class _PacedSampleCapture:
    """Fake cv2.VideoCapture yielding cached MPIIFaceGaze BGR frames paced at target FPS."""

    def __init__(self, frames_bgr: List[np.ndarray], target_fps: float = 30.0) -> None:
        self._frames = frames_bgr
        self._period_s = 1.0 / max(1.0, target_fps)
        self._idx = 0
        self._opened = True
        self._next_t = time.monotonic()

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, val: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._frames[0].shape[1])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._frames[0].shape[0])
        if prop == cv2.CAP_PROP_FPS:
            return round(1.0 / self._period_s, 1)
        return 0.0

    def read(self):
        now = time.monotonic()
        if now < self._next_t:
            time.sleep(self._next_t - now)
        self._next_t = max(time.monotonic(), self._next_t) + self._period_s
        fr = self._frames[self._idx % len(self._frames)]
        self._idx += 1
        return True, fr

    def release(self) -> None:
        self._opened = False


def _load_sample_frames(max_images: int = 24) -> List[np.ndarray]:
    root = Path("/tmp/mpii_p12_val/Data")
    frames: List[np.ndarray] = []
    if root.is_dir():
        for p in sorted(root.glob("p*/day*/*.jpg")):
            img = cv2.imread(str(p))
            if img is not None and img.size > 0:
                frames.append(cv2.resize(img, (640, 480)))
                if len(frames) >= max_images:
                    break
    if not frames:
        frames.append(np.full((480, 640, 3), 120, dtype=np.uint8))
    return frames


def _run_model_only(backend: str, threads: int, n_warmup: int = 10, n_iters: int = 50) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    le = rng.normal(0.0, 1.0, size=(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32)
    re = rng.normal(0.0, 1.0, size=(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)).astype(np.float32)
    fg = rng.normal(0.0, 0.2, size=(1, FACE_GEOM_DIM)).astype(np.float32)
    times_ms: List[float] = []

    if backend in ("gazenet_ds_cnn_full", "gazenet_mobilenetv3_full"):
        ckpt = (
            PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.pt"
            if backend == "gazenet_ds_cnn_full"
            else PROJECT_ROOT / "models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt"
        )
        model, _ = load_gazenet_checkpoint(ckpt)
        le_t, re_t, fg_t = torch.from_numpy(le), torch.from_numpy(re), torch.from_numpy(fg)
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(le_t, re_t, fg_t)
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = model(le_t, re_t, fg_t)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    elif backend in ("gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx"):
        import onnxruntime as ort

        onnx_p = (
            PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
            if backend == "gazenet_ds_cnn_onnx"
            else PROJECT_ROOT / "models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx"
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
        g_name, o_name, _ = resolve_onnx_gazenet_io_names(sess)
        feed = {"left_eye": le, "right_eye": re, g_name: fg}
        for _ in range(n_warmup):
            _ = sess.run([o_name], feed)
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = sess.run([o_name], feed)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        # Hybrid runs DS-CNN + MobileNetV3 in PyTorch
        m1, _ = load_gazenet_checkpoint(PROJECT_ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.pt")
        m2, _ = load_gazenet_checkpoint(PROJECT_ROOT / "models/gaze_net/mobilenetv3_full/argus_gazenet_best.pt")
        le_t, re_t, fg_t = torch.from_numpy(le), torch.from_numpy(re), torch.from_numpy(fg)
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = m1(le_t, re_t, fg_t)
                _ = m2(le_t, re_t, fg_t)
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = m1(le_t, re_t, fg_t)
                _ = m2(le_t, re_t, fg_t)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "theoretical_max_fps": round(1000.0 / max(1e-3, float(np.mean(arr))), 1),
    }


def run_worker(backend: str, threads: int, n_frames: int = 45) -> Dict[str, Any]:
    configure_bounded_cpu_threads(threads)
    frames_bgr = _load_sample_frames()
    model_only = _run_model_only(backend, threads)

    face_lm = MediaPipeFaceLandmarker(FaceLandmarkerConfig(model_path=DEFAULT_FACE_MODEL_PATH, num_faces=1))
    assert face_lm.initialize(), "Failed to initialize MediaPipeFaceLandmarker"
    eng = GazeInferenceEngine(
        GazeInferenceConfig(backend=backend, allow_geometric_fallback=False, cpu_threads=threads)
    )
    assert eng.initialize(), f"Failed to initialize {backend}: {eng.last_error}"

    cam = OpenCVCamera(
        camera_index=0,
        width=640,
        height=480,
        target_fps=30.0,
        capture_factory=lambda idx, be: _PacedSampleCapture(frames_bgr, target_fps=30.0),
    )
    assert cam.open()
    slot = LatestFrameSlot(cam)
    slot.start()

    # Warmup 5 frames before timed measurement
    warm = 0
    while warm < 5:
        fr = slot.take_latest()
        if fr is not None and fr.is_valid:
            res = face_lm.process_frame(fr)
            raw_lm = getattr(face_lm, "last_raw_landmarks", None)
            eng.predict(fr.data, res, eye_state=EyeState.OPEN, timestamp_s=fr.timestamp_s, raw_face_landmarks=raw_lm)
            warm += 1
        else:
            time.sleep(0.002)

    dropped_before = slot.dropped_stale_frames
    e2e_ms: List[float] = []
    valid_preds = 0
    processed = 0
    wall_0 = time.perf_counter()
    cpu_0 = time.process_time()

    try:
        while processed < n_frames:
            fr = slot.take_latest()
            if fr is None or not fr.is_valid:
                time.sleep(0.001)
                continue
            t0 = time.perf_counter()
            res = face_lm.process_frame(fr)
            raw_lm = getattr(face_lm, "last_raw_landmarks", None)
            gres = eng.predict(fr.data, res, eye_state=EyeState.OPEN, timestamp_s=fr.timestamp_s, raw_face_landmarks=raw_lm)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
            if gres.valid:
                valid_preds += 1
            processed += 1
    finally:
        wall_s = max(1e-6, time.perf_counter() - wall_0)
        cpu_s = max(0.0, time.process_time() - cpu_0)
        dropped_during = max(0, slot.dropped_stale_frames - dropped_before)
        mem = _read_proc_mem_mb()
        slot.stop()
        cam.release()
        face_lm.close()

    arr = np.asarray(e2e_ms, dtype=np.float64)
    n_cores = os.cpu_count() or 1
    return {
        "backend": backend,
        "threads": threads,
        "model_only": model_only,
        "e2e_pipeline": {
            "frames_processed": processed,
            "valid_gaze_predictions": valid_preds,
            "mean_ms": round(float(np.mean(arr)), 3),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "pipeline_fps_achieved": round(float(processed) / wall_s, 2),
            "pipeline_processing_capacity_fps": round(1000.0 / max(1e-3, float(np.mean(arr))), 2),
            "cpu_usage_pct_single_core": round((cpu_s / wall_s) * 100.0, 1),
            "cpu_usage_pct_total_logical_cpus": round(((cpu_s / wall_s) * 100.0) / float(n_cores), 1),
            "rss_mb": mem["rss_mb"],
            "peak_rss_mb": mem["peak_rss_mb"],
            "dropped_stale_frames_30fps_source": dropped_during,
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark P12.1 GazeNet backends on local CPU")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--backend", default="gazenet_ds_cnn_full")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--frames", type=int, default=45)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports/P12_1_BACKEND_BENCHMARK.json")
    args = p.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.backend, args.threads, n_frames=args.frames)))
        return 0

    results: List[Dict[str, Any]] = []
    for threads in (2, 4):
        for be in BENCH_BACKENDS:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", "--backend", be, "--threads", str(threads), "--frames", str(args.frames)],
                capture_output=True,
                text=True,
                check=True,
            )
            last_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
            results.append(json.loads(last_line))

    report = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "benchmark_scope_note": "Isolated subprocess per (backend, threads) on local host CPU using 30fps paced OpenCVCamera fixture over cached MPIIFaceGaze frames; not Raspberry Pi 4 hardware measurements.",
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
