"""Automated unit tests for OpenCVCamera and P1 safety invariants using mocked capture."""

import time
import unittest

import numpy as np

from src.camera import CameraFrame, CameraStatus, OpenCVCamera
from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hardware import DryRunMotorDriver


class _FakeVideoCapture:
    """In-memory mock mimicking cv2.VideoCapture behavior."""

    def __init__(
        self,
        *,
        opened: bool = True,
        frames=None,
        actual_width: int = 640,
        actual_height: int = 480,
        reported_fps: float = 30.0,
        raise_on_read: bool = False,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else []
        self._actual_width = actual_width
        self._actual_height = actual_height
        self._reported_fps = reported_fps
        self._raise_on_read = raise_on_read
        self.released = False
        self.set_calls = []

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((prop_id, value))
        return True

    def get(self, prop_id: int) -> float:
        import cv2

        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._actual_width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._actual_height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._reported_fps)
        if prop_id == cv2.CAP_PROP_FOURCC:
            for pid, val in reversed(self.set_calls):
                if pid == cv2.CAP_PROP_FOURCC:
                    return float(val)
        return 0.0

    def getBackendName(self) -> str:
        return "MOCK_V4L2"

    def read(self):
        if self._raise_on_read:
            raise RuntimeError("Simulated USB camera unplug")
        if not self._frames:
            return False, None
        return self._frames.pop(0)

    def release(self) -> None:
        self.released = True
        self._opened = False


class TestOpenCVCameraAndSafety(unittest.TestCase):
    """Covers all 9 P1 camera & safety test cases without touching real hardware."""

    def setUp(self) -> None:
        self.fusion = SafetyFusionEngine(FusionConfig(max_frame_age_s=0.5))
        self.controller = SafetyController(SafetyConfig(command_timeout_s=0.5))
        self.driver = DryRunMotorDriver()

    def tearDown(self) -> None:
        self.driver.close()

    def test_1_successful_camera_initialization(self) -> None:
        fake_cap = _FakeVideoCapture(opened=True, actual_width=640, actual_height=480, reported_fps=30.0)
        cam = OpenCVCamera(
            camera_index=0,
            width=640,
            height=480,
            target_fps=30.0,
            capture_factory=lambda idx, backend: fake_cap,
        )
        self.assertTrue(cam.open())
        self.assertTrue(cam.is_opened())
        self.assertTrue(cam.connected)
        self.assertEqual(cam.actual_width, 640)
        self.assertEqual(cam.actual_height, 480)
        self.assertEqual(cam.reported_fps, 30.0)
        self.assertEqual(cam.backend_name, "MOCK_V4L2")
        cam.release()

    def test_2_valid_frame_capture(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(opened=True, frames=[(True, img)])
        cam = OpenCVCamera(capture_factory=lambda idx, backend: fake_cap)
        self.assertTrue(cam.open())

        frame = cam.read()
        self.assertTrue(frame.is_valid)
        self.assertEqual(frame.status, CameraStatus.OK)
        self.assertEqual(frame.width, 640)
        self.assertEqual(frame.height, 480)
        self.assertEqual(frame.frame_id, 1)
        self.assertGreater(frame.timestamp_s, 0.0)
        cam.release()

    def test_3_invalid_frame_handling_produces_stop(self) -> None:
        empty_img = np.empty((0, 0, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(
            opened=True,
            frames=[(True, None), (True, empty_img), (False, np.zeros((480, 640, 3), dtype=np.uint8))],
        )
        cam = OpenCVCamera(capture_factory=lambda idx, backend: fake_cap)
        cam.open()

        for _ in range(3):
            frame = cam.read()
            self.assertFalse(frame.is_valid)
            self.assertEqual(frame.status, CameraStatus.READ_FAILED)
            fused = self.fusion.fuse(MultimodalInput(frame=frame), now_s=frame.timestamp_s)
            vetted = self.controller.evaluate(fused, camera_ok=frame.is_valid, now_s=frame.timestamp_s)
            self.assertEqual(vetted.command, WheelchairCommand.STOP)
        cam.release()

    def test_4_camera_initialization_failure_produces_stop(self) -> None:
        closed_cap = _FakeVideoCapture(opened=False)
        cam = OpenCVCamera(capture_factory=lambda idx, backend: closed_cap)
        self.assertFalse(cam.open())
        self.assertFalse(cam.is_opened())
        self.assertTrue(closed_cap.released)

        def raising_factory(idx, backend):
            raise OSError("Device /dev/video0 busy")

        cam_exc = OpenCVCamera(capture_factory=raising_factory)
        self.assertFalse(cam_exc.open())
        self.assertIn("Device /dev/video0 busy", cam_exc.last_error or "")

        vetted = self.controller.evaluate(None, camera_ok=False, now_s=time.monotonic())
        self.assertEqual(vetted.command, WheelchairCommand.STOP)
        self.assertEqual(vetted.reason, "camera_failure")

    def test_5_camera_disconnection_mid_stream_produces_stop(self) -> None:
        good_img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(opened=True, frames=[(True, good_img)])
        cam = OpenCVCamera(capture_factory=lambda idx, backend: fake_cap)
        cam.open()

        first = cam.read()
        self.assertTrue(first.is_valid)

        # Next read has no frames (simulated disconnect)
        second = cam.read()
        self.assertFalse(second.is_valid)
        self.assertEqual(second.status, CameraStatus.READ_FAILED)
        self.assertFalse(cam.connected)

        # Read raising an exception also degrades safely to STOP
        exc_cap = _FakeVideoCapture(opened=True, raise_on_read=True)
        cam_exc = OpenCVCamera(capture_factory=lambda idx, backend: exc_cap)
        cam_exc.open()
        err_frame = cam_exc.read()
        self.assertFalse(err_frame.is_valid)
        self.assertEqual(err_frame.status, CameraStatus.READ_FAILED)

        fused = self.fusion.fuse(MultimodalInput(frame=err_frame), now_s=err_frame.timestamp_s)
        vetted = self.controller.evaluate(fused, camera_ok=err_frame.is_valid, now_s=err_frame.timestamp_s)
        self.assertEqual(vetted.command, WheelchairCommand.STOP)
        cam.release()
        cam_exc.release()

    def test_6_frame_timestamp_validation_is_monotonic(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(opened=True, frames=[(True, img), (True, img), (True, img)])
        cam = OpenCVCamera(capture_factory=lambda idx, backend: fake_cap)
        cam.open()

        timestamps = []
        for _ in range(3):
            time.sleep(0.002)
            timestamps.append(cam.read().timestamp_s)

        self.assertLess(timestamps[0], timestamps[1])
        self.assertLess(timestamps[1], timestamps[2])
        self.assertGreater(cam.measured_fps, 0.0)
        cam.release()

    def test_7_stale_frame_handling_produces_stop(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        stale_frame = CameraFrame(
            data=img,
            width=640,
            height=480,
            timestamp_s=10.0,
            frame_id=1,
            status=CameraStatus.OK,
        )
        fused = self.fusion.fuse(MultimodalInput(frame=stale_frame, timestamp_s=12.0), now_s=12.0)
        self.assertEqual(fused.command, WheelchairCommand.STOP)
        self.assertEqual(fused.reason, "stale_camera_frame")

        vetted = self.controller.evaluate(fused, camera_ok=True, now_s=12.0)
        self.assertEqual(vetted.command, WheelchairCommand.STOP)

    def test_8_resource_cleanup_on_release_and_context_manager(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(opened=True, frames=[(True, img)])
        with OpenCVCamera(capture_factory=lambda idx, backend: fake_cap) as cam:
            self.assertTrue(cam.is_opened())
            self.assertTrue(cam.read().is_valid)

        self.assertTrue(fake_cap.released)
        self.assertFalse(cam.is_opened())
        # Idempotent second release does not raise
        cam.release()

        # Reading after release returns UNAVAILABLE
        post_release = cam.read()
        self.assertFalse(post_release.is_valid)
        self.assertEqual(post_release.status, CameraStatus.UNAVAILABLE)

    def test_9_default_stop_behavior_throughout_p1(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = _FakeVideoCapture(opened=True, frames=[(True, img)])
        with OpenCVCamera(capture_factory=lambda idx, backend: fake_cap) as cam:
            frame = cam.read()
            fused = self.fusion.fuse(MultimodalInput(frame=frame), now_s=frame.timestamp_s)
            vetted = self.controller.evaluate(fused, camera_ok=frame.is_valid, now_s=frame.timestamp_s)
            self.driver.send_command(vetted)

            self.assertEqual(self.controller.current_command, WheelchairCommand.STOP)
            self.assertEqual(self.driver.current_command, WheelchairCommand.STOP)

    def test_10_optional_fourcc_and_buffer_size_validation(self) -> None:
        import cv2

        fake_cap = _FakeVideoCapture(opened=True)
        cam = OpenCVCamera(
            fourcc="mjpg",
            buffer_size=1,
            capture_factory=lambda idx, backend: fake_cap,
        )
        self.assertTrue(cam.open())
        self.assertEqual(cam.reported_fourcc, "MJPG")
        set_props = {pid for pid, _ in fake_cap.set_calls}
        self.assertIn(cv2.CAP_PROP_FOURCC, set_props)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            self.assertIn(cv2.CAP_PROP_BUFFERSIZE, set_props)
        cam.release()

        with self.assertRaises(ValueError):
            OpenCVCamera(fourcc="BAD")
        with self.assertRaises(ValueError):
            OpenCVCamera(buffer_size=0)


if __name__ == "__main__":
    unittest.main()
