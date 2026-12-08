"""Automated tests for scripts/benchmark_camera.py using mocked camera input."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from scripts.benchmark_camera import run_benchmark
from src.camera import CameraFrame, CameraSource, CameraStatus


class _MockBenchmarkCamera(CameraSource):
    """Mock CameraSource emitting configurable valid/invalid frames."""

    def __init__(self, *, open_ok: bool = True, fail_every: int = 0) -> None:
        self._open_ok = open_ok
        self._opened = False
        self._fail_every = fail_every
        self._calls = 0
        self.released = False
        self.actual_width = 640
        self.actual_height = 480
        self.reported_fps = 30.0
        self.backend_name = "MOCK_V4L2"
        self.last_error = None if open_ok else "mock_open_failure"
        self._img = np.zeros((480, 640, 3), dtype=np.uint8)

    def open(self) -> bool:
        if not self._open_ok:
            return False
        self._opened = True
        return True

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> CameraFrame:
        self._calls += 1
        time.sleep(0.002)
        ts = time.monotonic()
        if self._fail_every > 0 and self._calls % self._fail_every == 0:
            return CameraFrame(
                data=None,
                width=0,
                height=0,
                timestamp_s=ts,
                frame_id=self._calls,
                status=CameraStatus.READ_FAILED,
            )
        return CameraFrame(
            data=self._img,
            width=640,
            height=480,
            timestamp_s=ts,
            frame_id=self._calls,
            status=CameraStatus.OK,
        )

    def release(self) -> None:
        self._opened = False
        self.released = True


class TestCameraBenchmark(unittest.TestCase):
    """Verify benchmark telemetry, safety invariants, and cleanup."""

    def test_benchmark_metrics_and_stop_invariant_with_invalid_frames(self) -> None:
        cam = _MockBenchmarkCamera(open_ok=True, fail_every=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "bench.json"
            report = run_benchmark(
                duration_s=0.05,
                window_s=0.02,
                output_path=out_path,
                camera_factory=lambda: cam,
            )
            self.assertTrue(out_path.exists())
            disk_report = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(disk_report["project"], "NRL_ARGUS")
        fm = disk_report["frame_metrics"]
        self.assertGreater(fm["successful_reads"], 0)
        self.assertGreater(fm["failed_reads"], 0)
        self.assertEqual(fm["total_read_attempts"], fm["successful_reads"] + fm["failed_reads"])
        self.assertGreater(fm["average_measured_fps"], 0.0)

        lat = disk_report["latency_metrics"]["camera_read_latency_ms"]
        self.assertGreater(lat["avg_ms"], 0.0)
        self.assertGreaterEqual(lat["p95_ms"], lat["median_ms"])

        rel = disk_report["reliability_and_safety"]
        self.assertTrue(rel["dry_run_mode"])
        self.assertTrue(rel["only_stop_emitted"])
        self.assertEqual(rel["final_command"], "STOP")
        self.assertEqual(rel["images_saved"], 0)
        self.assertTrue(rel["cleanup_ok"])
        self.assertTrue(cam.released)

    def test_benchmark_handles_camera_init_failure_safely(self) -> None:
        cam = _MockBenchmarkCamera(open_ok=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "bench_fail.json"
            report = run_benchmark(
                duration_s=0.05,
                window_s=0.02,
                output_path=out_path,
                camera_factory=lambda: cam,
            )

        rel = report["reliability_and_safety"]
        self.assertTrue(rel["camera_init_failed"])
        self.assertTrue(rel["only_stop_emitted"])
        self.assertEqual(rel["final_command"], "STOP")
        self.assertTrue(rel["cleanup_ok"])
        self.assertTrue(cam.released)


if __name__ == "__main__":
    unittest.main()
