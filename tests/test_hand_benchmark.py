"""Automated tests for scripts/benchmark_hand_landmarks.py using mocked camera and detector."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.benchmark_hand_landmarks import run_hand_benchmark
from src.camera import CameraFrame, CameraSource, CameraStatus
from src.hand import DEFAULT_HAND_MODEL_PATH, HandLandmarkerConfig, MediaPipeHandLandmarker


class _MockCamera(CameraSource):
    def __init__(self, *, open_ok: bool = True, fail_indices=None) -> None:
        self._open_ok = open_ok
        self._opened = False
        self._calls = 0
        self._fail_indices = set(fail_indices or [])
        self.released = False
        self.actual_width = 640
        self.actual_height = 480
        self.reported_fps = 30.0
        self.backend_name = "MOCK_V4L2"
        self.last_error = None if open_ok else "mock_camera_open_failed"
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
        if self._calls in self._fail_indices:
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


class _SequenceFakeDetector:
    """Cycles through a deterministic sequence of hand / no-hand / degenerate detections."""

    def __init__(self) -> None:
        self._step = 0
        self.closed = False
        self._valid_lms = [
            SimpleNamespace(x=0.1 + 0.02 * i, y=0.2 + 0.01 * i, z=-0.005 * i)
            for i in range(21)
        ]
        self._degen_lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]

    def detect_for_video(self, mp_image, timestamp_ms: int):
        self._step += 1
        time.sleep(0.001)
        mod = self._step % 6
        if mod in (1, 2):
            return SimpleNamespace(
                hand_landmarks=[self._valid_lms],
                handedness=[[SimpleNamespace(category_name="Right", score=0.95)]],
            )
        if mod == 3:
            return SimpleNamespace(
                hand_landmarks=[self._valid_lms],
                handedness=[[SimpleNamespace(category_name="Left", score=0.91)]],
            )
        if mod == 4:
            # Tracking loss (no hand)
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        if mod == 5:
            # Degenerate zero-scale landmarks -> rejected as invalid
            return SimpleNamespace(
                hand_landmarks=[self._degen_lms],
                handedness=[[SimpleNamespace(category_name="Left", score=0.70)]],
            )
        # Reacquisition on mod == 0
        return SimpleNamespace(
            hand_landmarks=[self._valid_lms],
            handedness=[[SimpleNamespace(category_name="Right", score=0.94)]],
        )

    def close(self) -> None:
        self.closed = True


class TestHandLandmarkBenchmark(unittest.TestCase):
    """Verify guided stages, metrics, invalid sample rejection, cleanup, and STOP safety."""

    def test_guided_hand_benchmark_metrics_stages_and_cleanup(self) -> None:
        cam = _MockCamera(open_ok=True, fail_indices={2})
        detector = _SequenceFakeDetector()
        landmarker = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=DEFAULT_HAND_MODEL_PATH),
            landmarker_factory=lambda cfg: detector,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hand_bench.json"
            report = run_hand_benchmark(
                duration_s=0.12,
                window_s=0.03,
                guided=True,
                output_path=out_path,
                camera_factory=lambda: cam,
                landmarker_factory=lambda: landmarker,
            )
            self.assertTrue(out_path.exists())
            disk = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(disk["project"], "NRL_ARGUS")
        self.assertEqual(len(disk["guided_stages"]), 6)

        fm = disk["frame_and_landmark_metrics"]
        self.assertGreater(fm["total_frames_processed"], 6)
        self.assertEqual(fm["failed_camera_reads"], 1)
        self.assertGreater(fm["frames_with_detected_hands"], 0)
        self.assertGreater(fm["frames_without_detected_hands"], 0)
        self.assertEqual(
            fm["frames_with_21_valid_landmarks"],
            fm["valid_normalized_feature_vectors"],
        )
        self.assertGreater(fm["invalid_landmark_samples"], 0)
        self.assertGreater(fm["handedness_distribution"]["Right"], 0)
        self.assertGreater(fm["hand_tracking_loss_events"], 0)
        self.assertGreater(fm["hand_reacquisition_events"], 0)

        lat = disk["latency_metrics"]
        self.assertGreater(lat["camera_read_latency_ms"]["avg_ms"], 0.0)
        self.assertGreater(lat["mediapipe_inference_latency_ms"]["avg_ms"], 0.0)
        self.assertGreater(lat["feature_extraction_latency_ms"]["avg_ms"], 0.0)

        safe = disk["safety_and_cleanup"]
        self.assertTrue(safe["dry_run_mode"])
        self.assertTrue(safe["only_stop_emitted"])
        self.assertEqual(safe["final_command"], "STOP")
        self.assertEqual(safe["stale_feature_violations"], 0)
        self.assertEqual(safe["images_saved"], 0)
        self.assertEqual(safe["videos_saved"], 0)
        self.assertTrue(safe["resource_cleanup_status"]["cleanup_ok"])
        self.assertTrue(cam.released)
        self.assertTrue(detector.closed)

    def test_hand_benchmark_handles_missing_model_safely(self) -> None:
        cam = _MockCamera(open_ok=True)
        bad_landmarker = MediaPipeHandLandmarker(
            HandLandmarkerConfig(model_path=Path("models/hand/nonexistent.task"))
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hand_bench_fail.json"
            report = run_hand_benchmark(
                duration_s=0.05,
                window_s=0.02,
                guided=False,
                output_path=out_path,
                camera_factory=lambda: cam,
                landmarker_factory=lambda: bad_landmarker,
            )

        safe = report["safety_and_cleanup"]
        self.assertTrue(safe["init_failed"])
        self.assertTrue(safe["only_stop_emitted"])
        self.assertEqual(safe["final_command"], "STOP")
        self.assertTrue(safe["resource_cleanup_status"]["cleanup_ok"])


if __name__ == "__main__":
    unittest.main()
