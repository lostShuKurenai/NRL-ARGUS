"""OpenCV-based local webcam implementation of CameraSource."""

from collections import deque
import logging
import sys
import time
from typing import Any, Callable, Deque, Optional

from src.camera.base import CameraFrame, CameraSource, CameraStatus

logger = logging.getLogger(__name__)


class OpenCVCamera(CameraSource):
    """Local camera reader backed by OpenCV VideoCapture with measured telemetry."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 30.0,
        backend: Optional[int] = None,
        fps_window: int = 30,
        capture_factory: Optional[Callable[[int, Optional[int]], Any]] = None,
        fourcc: Optional[str] = None,
        buffer_size: Optional[int] = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Resolution must be positive, got {width}x{height}")
        if target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {target_fps}")
        if fps_window < 2:
            raise ValueError(f"fps_window must be >= 2, got {fps_window}")
        if fourcc is not None and len(fourcc.strip()) != 4:
            raise ValueError(f"fourcc must be a 4-character code (e.g. 'MJPG'), got {fourcc!r}")
        if buffer_size is not None and buffer_size <= 0:
            raise ValueError(f"buffer_size must be positive, got {buffer_size}")

        self.camera_index = camera_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = float(target_fps)
        self.backend = backend
        self._capture_factory = capture_factory
        self.requested_fourcc = fourcc.strip().upper() if fourcc is not None else None
        self.requested_buffer_size = int(buffer_size) if buffer_size is not None else None

        self._cap: Optional[Any] = None
        self._connected: bool = False
        self._frame_id: int = 0
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._reported_fps: float = 0.0
        self._reported_fourcc: str = "UNKNOWN"
        self._backend_name: str = "UNKNOWN"
        self._last_error: Optional[str] = None
        self._timestamps: Deque[float] = deque(maxlen=fps_window)

    @property
    def connected(self) -> bool:
        """Return True when the camera is open and has not encountered a read failure."""
        return self._connected and self.is_opened()

    @property
    def actual_width(self) -> int:
        return self._actual_width

    @property
    def actual_height(self) -> int:
        return self._actual_height

    @property
    def reported_fps(self) -> float:
        return self._reported_fps

    @property
    def reported_fourcc(self) -> str:
        return self._reported_fourcc

    @property
    def measured_fps(self) -> float:
        """Compute empirical FPS from recent monotonic frame timestamps."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def frame_count(self) -> int:
        return self._frame_id

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _create_capture(self) -> Any:
        if self._capture_factory is not None:
            return self._capture_factory(self.camera_index, self.backend)

        import cv2  # Deferred import so module metadata stays lightweight

        selected_backend = self.backend
        if selected_backend is None and sys.platform.startswith("linux"):
            selected_backend = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)
        if selected_backend is not None:
            return cv2.VideoCapture(self.camera_index, selected_backend)
        return cv2.VideoCapture(self.camera_index)

    def open(self) -> bool:
        """Initialize the webcam and inspect negotiated properties safely."""
        self.release()
        self._last_error = None
        self._timestamps.clear()

        try:
            cap = self._create_capture()
            if cap is None or not cap.isOpened():
                self._last_error = f"Failed to open camera index {self.camera_index}"
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                return False

            self._cap = cap
            self._configure_capture_properties(cap)
            self._read_reported_properties(cap)
            self._connected = True
            return True
        except Exception as exc:
            self._last_error = f"Camera initialization exception: {exc}"
            logger.exception("Failed to initialize OpenCVCamera(%s)", self.camera_index)
            self.release()
            return False

    def _configure_capture_properties(self, cap: Any) -> None:
        try:
            import cv2
        except ImportError:
            return

        if self.requested_fourcc is not None and hasattr(cv2, "VideoWriter_fourcc"):
            code = cv2.VideoWriter_fourcc(*self.requested_fourcc)
            cap.set(cv2.CAP_PROP_FOURCC, float(code))
        if self.requested_buffer_size is not None and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self.requested_buffer_size))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
        cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))

    def _read_reported_properties(self, cap: Any) -> None:
        try:
            import cv2

            self._actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self._actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            self._reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            if fourcc_int > 0:
                chars = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
                self._reported_fourcc = chars if chars.isprintable() else "UNKNOWN"
            else:
                self._reported_fourcc = "UNKNOWN"
        except Exception:
            self._actual_width = 0
            self._actual_height = 0
            self._reported_fps = 0.0
            self._reported_fourcc = "UNKNOWN"

        if hasattr(cap, "getBackendName"):
            try:
                self._backend_name = str(cap.getBackendName())
            except Exception:
                self._backend_name = "UNKNOWN"

    def is_opened(self) -> bool:
        """Return True when the underlying capture object is open."""
        if self._cap is None:
            return False
        try:
            return bool(self._cap.isOpened())
        except Exception:
            return False

    @staticmethod
    def _is_valid_image(frame: Any) -> tuple[bool, int, int]:
        if frame is None:
            return False, 0, 0
        shape = getattr(frame, "shape", None)
        size = getattr(frame, "size", 0)
        if shape is None or len(shape) < 2 or size <= 0:
            return False, 0, 0
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0:
            return False, 0, 0
        return True, width, height

    def read(self) -> CameraFrame:
        """Capture one frame, returning an invalid CameraFrame on failure or disconnect."""
        if not self.is_opened():
            self._connected = False
            ts = time.monotonic()
            return CameraFrame(
                data=None,
                width=0,
                height=0,
                timestamp_s=ts,
                frame_id=self._frame_id,
                status=CameraStatus.UNAVAILABLE,
            )

        try:
            ret, raw_frame = self._cap.read()
        except Exception as exc:
            self._connected = False
            self._last_error = f"Camera read exception: {exc}"
            logger.exception("Exception reading frame from camera %s", self.camera_index)
            return CameraFrame(
                data=None,
                width=0,
                height=0,
                timestamp_s=time.monotonic(),
                frame_id=self._frame_id,
                status=CameraStatus.READ_FAILED,
            )

        valid_shape, width, height = self._is_valid_image(raw_frame)
        ts = time.monotonic()
        if not ret or not valid_shape:
            self._connected = False
            self._last_error = "Camera returned invalid or empty frame"
            return CameraFrame(
                data=None,
                width=0,
                height=0,
                timestamp_s=ts,
                frame_id=self._frame_id,
                status=CameraStatus.READ_FAILED,
            )

        self._connected = True
        self._last_error = None
        self._frame_id += 1
        self._actual_width = width
        self._actual_height = height
        self._timestamps.append(ts)

        return CameraFrame(
            data=raw_frame,
            width=width,
            height=height,
            timestamp_s=ts,
            frame_id=self._frame_id,
            status=CameraStatus.OK,
        )

    def release(self) -> None:
        """Safely release the camera capture handle."""
        cap = self._cap
        self._cap = None
        self._connected = False
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                self._last_error = f"Camera release exception: {exc}"
                logger.warning("Exception releasing camera %s: %s", self.camera_index, exc)

    def __enter__(self) -> "OpenCVCamera":
        if not self.is_opened():
            self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
