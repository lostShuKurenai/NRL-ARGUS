"""MediaPipe Tasks FaceLandmarker wrapper for eye, iris, and head-pose extraction."""

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.camera.base import CameraFrame
from src.eye.features import EyeGeometryFeatures, extract_eye_geometry

logger = logging.getLogger(__name__)

DEFAULT_FACE_MODEL_PATH = Path("models/eye/face_landmarker.task")


@dataclass(frozen=True)
class FaceLandmarkerConfig:
    """Configuration for MediaPipe Tasks FaceLandmarker."""

    model_path: Path = DEFAULT_FACE_MODEL_PATH
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class FaceLandmarkResult:
    """Per-frame face, eye, and iris extraction result."""

    face_detected: bool
    valid: bool
    eye_geometry: Optional[EyeGeometryFeatures]
    timestamp_ms: int
    inference_latency_ms: float
    error: Optional[str] = None


class MediaPipeFaceLandmarker:
    """Extracts 478-point face/iris landmarks via MediaPipe Tasks VIDEO mode."""

    def __init__(
        self,
        config: Optional[FaceLandmarkerConfig] = None,
        landmarker_factory: Optional[Callable[[FaceLandmarkerConfig], Any]] = None,
    ) -> None:
        self.config = config or FaceLandmarkerConfig()
        self._landmarker_factory = landmarker_factory
        self._landmarker: Optional[Any] = None
        self._last_timestamp_ms: int = 0
        self._last_error: Optional[str] = None
        self.last_raw_landmarks: Optional[Any] = None

    @property
    def is_initialized(self) -> bool:
        return self._landmarker is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def initialize(self) -> bool:
        """Load the MediaPipe FaceLandmarker model safely."""
        self.close()
        self._last_error = None
        self._last_timestamp_ms = 0

        from src.runtime.paths import resolve_model_path

        model_path = resolve_model_path(self.config.model_path)
        if not model_path.is_file() or model_path.stat().st_size <= 0:
            self._last_error = f"Face landmarker model file missing or empty: {model_path}"
            logger.error(self._last_error)
            return False

        try:
            if self._landmarker_factory is not None:
                self._landmarker = self._landmarker_factory(self.config)
            else:
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision as mp_vision

                options = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_faces=self.config.num_faces,
                    min_face_detection_confidence=self.config.min_face_detection_confidence,
                    min_face_presence_confidence=self.config.min_face_presence_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=True,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            return self._landmarker is not None
        except Exception as exc:
            self._last_error = f"Failed to initialize FaceLandmarker: {exc}"
            logger.exception("FaceLandmarker initialization error")
            self._landmarker = None
            return False

    def _next_monotonic_timestamp_ms(self, frame_timestamp_s: float) -> int:
        candidate = int(round(frame_timestamp_s * 1000.0))
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def process_frame(self, frame: Optional[CameraFrame]) -> FaceLandmarkResult:
        """Detect face/eye/iris landmarks from a BGR CameraFrame."""
        if not self.is_initialized:
            return FaceLandmarkResult(
                face_detected=False,
                valid=False,
                eye_geometry=None,
                timestamp_ms=self._last_timestamp_ms,
                inference_latency_ms=0.0,
                error="face_landmarker_not_initialized",
            )

        if (
            frame is None
            or not frame.is_valid
            or not isinstance(frame.data, np.ndarray)
            or frame.data.ndim != 3
            or frame.data.shape[2] != 3
        ):
            return FaceLandmarkResult(
                face_detected=False,
                valid=False,
                eye_geometry=None,
                timestamp_ms=self._last_timestamp_ms,
                inference_latency_ms=0.0,
                error="invalid_camera_frame",
            )

        timestamp_ms = self._next_monotonic_timestamp_ms(frame.timestamp_s)

        try:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame.data, cv2.COLOR_BGR2RGB))
            if self._landmarker_factory is not None:
                mp_image = rgb
            else:
                import mediapipe as mp

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            t0 = time.perf_counter()
            detection = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self._last_error = f"FaceLandmarker inference exception: {exc}"
            self.last_raw_landmarks = None
            logger.exception("FaceLandmarker inference error")
            return FaceLandmarkResult(
                face_detected=False,
                valid=False,
                eye_geometry=None,
                timestamp_ms=timestamp_ms,
                inference_latency_ms=0.0,
                error=str(exc),
            )

        faces = getattr(detection, "face_landmarks", None) or []
        if not faces:
            self.last_raw_landmarks = None
            return FaceLandmarkResult(
                face_detected=False,
                valid=True,
                eye_geometry=None,
                timestamp_ms=timestamp_ms,
                inference_latency_ms=latency_ms,
            )

        self.last_raw_landmarks = faces[0]

        mats = getattr(detection, "facial_transformation_matrixes", None) or []
        mat0 = mats[0] if mats else None
        geom = extract_eye_geometry(
            faces[0],
            image_width=frame.width,
            image_height=frame.height,
            transform_matrix=mat0,
        )
        return FaceLandmarkResult(
            face_detected=True,
            valid=geom.valid,
            eye_geometry=geom if geom.valid else None,
            timestamp_ms=timestamp_ms,
            inference_latency_ms=latency_ms,
            error=geom.error,
        )

    def close(self) -> None:
        lm = self._landmarker
        self._landmarker = None
        self.last_raw_landmarks = None
        if lm is not None and hasattr(lm, "close"):
            try:
                lm.close()
            except Exception as exc:
                self._last_error = f"FaceLandmarker close exception: {exc}"

    def __enter__(self) -> "MediaPipeFaceLandmarker":
        if not self.is_initialized:
            self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
