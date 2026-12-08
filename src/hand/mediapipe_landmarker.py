"""MediaPipe Tasks HandLandmarker wrapper for real-time 21-point landmark extraction."""

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.camera.base import CameraFrame
from src.hand.features import (
    extract_landmark_array,
    is_valid_normalized_feature,
    normalize_hand_landmarks,
)

logger = logging.getLogger(__name__)

DEFAULT_HAND_MODEL_PATH = Path("models/hand/hand_landmarker.task")


@dataclass(frozen=True)
class HandLandmarkerConfig:
    """Configuration for MediaPipe Tasks HandLandmarker."""

    model_path: Path = DEFAULT_HAND_MODEL_PATH
    num_hands: int = 1
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_handedness_confidence: float = 0.65
    mirror_input: bool = False


@dataclass(frozen=True)
class HandLandmarkResult:
    """Structured output of hand landmark extraction for a single frame.

    Note: `handedness_score` is MediaPipe's Left/Right handedness confidence,
    NOT a gesture classification confidence.
    """

    hand_detected: bool
    valid: bool
    landmarks: Optional[np.ndarray]
    normalized_features: Optional[np.ndarray]
    handedness: Optional[str]
    handedness_score: Optional[float]
    timestamp_ms: int
    inference_latency_ms: float
    feature_latency_ms: float = 0.0
    error: Optional[str] = None
    hand_count: int = 1


class MediaPipeHandLandmarker:
    """Extracts 21 3D hand landmarks using the MediaPipe Tasks Vision VIDEO API."""

    def __init__(
        self,
        config: Optional[HandLandmarkerConfig] = None,
        landmarker_factory: Optional[Callable[[HandLandmarkerConfig], Any]] = None,
    ) -> None:
        self.config = config or HandLandmarkerConfig()
        self._landmarker_factory = landmarker_factory
        self._landmarker: Optional[Any] = None
        self._last_timestamp_ms: int = 0
        self._last_error: Optional[str] = None

    @property
    def is_initialized(self) -> bool:
        """Return True when the underlying MediaPipe HandLandmarker is active."""
        return self._landmarker is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def last_timestamp_ms(self) -> int:
        return self._last_timestamp_ms

    def initialize(self) -> bool:
        """Load the MediaPipe HandLandmarker model safely."""
        self.close()
        self._last_error = None
        self._last_timestamp_ms = 0

        from src.runtime.paths import resolve_model_path

        model_path = resolve_model_path(self.config.model_path)
        if not model_path.is_file() or model_path.stat().st_size <= 0:
            self._last_error = f"Hand landmarker model file missing or empty: {model_path}"
            logger.error(self._last_error)
            return False

        try:
            if self._landmarker_factory is not None:
                self._landmarker = self._landmarker_factory(self.config)
            else:
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision as mp_vision

                base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=self.config.num_hands,
                    min_hand_detection_confidence=self.config.min_hand_detection_confidence,
                    min_hand_presence_confidence=self.config.min_hand_presence_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                )
                self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
            return self._landmarker is not None
        except Exception as exc:
            self._last_error = f"Failed to initialize HandLandmarker: {exc}"
            logger.exception("HandLandmarker initialization error")
            self._landmarker = None
            return False

    def _next_monotonic_timestamp_ms(self, frame_timestamp_s: float) -> int:
        candidate_ms = int(round(frame_timestamp_s * 1000.0))
        if candidate_ms <= self._last_timestamp_ms:
            candidate_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate_ms
        return candidate_ms

    @staticmethod
    def _is_valid_bgr_image(image: Any) -> bool:
        if not isinstance(image, np.ndarray):
            return False
        if image.ndim != 3 or image.shape[2] != 3 or image.size <= 0:
            return False
        return True

    def _make_mp_image(self, rgb_image: np.ndarray) -> Any:
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    def process_frame(self, frame: Optional[CameraFrame]) -> HandLandmarkResult:
        """Detect single-hand 21 landmarks from a BGR CameraFrame without caching state."""
        if not self.is_initialized:
            return HandLandmarkResult(
                hand_detected=False,
                valid=False,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=self._last_timestamp_ms,
                inference_latency_ms=0.0,
                error="landmarker_not_initialized",
            )

        if frame is None or not frame.is_valid or not self._is_valid_bgr_image(frame.data):
            return HandLandmarkResult(
                hand_detected=False,
                valid=False,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=self._last_timestamp_ms,
                inference_latency_ms=0.0,
                error="invalid_camera_frame",
            )

        timestamp_ms = self._next_monotonic_timestamp_ms(frame.timestamp_s)

        try:
            rgb_image = np.ascontiguousarray(cv2.cvtColor(frame.data, cv2.COLOR_BGR2RGB))
            mp_image = (
                rgb_image
                if self._landmarker_factory is not None
                else self._make_mp_image(rgb_image)
            )
            t0 = time.perf_counter()
            detection = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self._last_error = f"HandLandmarker inference exception: {exc}"
            logger.exception("HandLandmarker inference error")
            return HandLandmarkResult(
                hand_detected=False,
                valid=False,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=timestamp_ms,
                inference_latency_ms=0.0,
                error=str(exc),
            )

        hand_list = getattr(detection, "hand_landmarks", None) or []
        if not hand_list:
            return HandLandmarkResult(
                hand_detected=False,
                valid=True,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=timestamp_ms,
                inference_latency_ms=latency_ms,
                hand_count=0,
            )

        t_feat_start = time.perf_counter()
        try:
            coords = extract_landmark_array(hand_list[0])
            handedness_label: Optional[str] = None
            handedness_score: Optional[float] = None
            handedness_list = getattr(detection, "handedness", None) or []
            if handedness_list and handedness_list[0]:
                top_cat = handedness_list[0][0]
                raw_cat = getattr(top_cat, "category_name", None)
                score_val = getattr(top_cat, "score", None)
                if score_val is not None:
                    handedness_score = float(score_val)
                if raw_cat in ("Left", "Right") and (
                    handedness_score is None or handedness_score >= float(self.config.min_handedness_confidence)
                ):
                    handedness_label = str(raw_cat)
                elif raw_cat is not None or handedness_score is not None:
                    handedness_label = "UNKNOWN"
            if bool(getattr(self.config, "mirror_input", False)):
                coords = coords.copy()
                coords[:, 0] = 1.0 - coords[:, 0]
                if handedness_label == "Left":
                    handedness_label = "Right"
                elif handedness_label == "Right":
                    handedness_label = "Left"
            features = normalize_hand_landmarks(coords)
            if not is_valid_normalized_feature(features):
                raise ValueError("Normalized feature vector rejected by safety invariants")
        except ValueError as exc:
            feature_ms = (time.perf_counter() - t_feat_start) * 1000.0
            return HandLandmarkResult(
                hand_detected=False,
                valid=False,
                landmarks=None,
                normalized_features=None,
                handedness=None,
                handedness_score=None,
                timestamp_ms=timestamp_ms,
                inference_latency_ms=latency_ms,
                feature_latency_ms=feature_ms,
                error=f"invalid_landmarks: {exc}",
            )
        feature_ms = (time.perf_counter() - t_feat_start) * 1000.0

        return HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=coords,
            normalized_features=features,
            handedness=handedness_label,
            handedness_score=handedness_score,
            timestamp_ms=timestamp_ms,
            inference_latency_ms=latency_ms,
            feature_latency_ms=feature_ms,
            hand_count=int(len(hand_list)),
        )

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources safely."""
        landmarker = self._landmarker
        self._landmarker = None
        if landmarker is not None and hasattr(landmarker, "close"):
            try:
                landmarker.close()
            except Exception as exc:
                self._last_error = f"HandLandmarker close exception: {exc}"
                logger.warning("Failed to close HandLandmarker cleanly: %s", exc)

    def __enter__(self) -> "MediaPipeHandLandmarker":
        if not self.is_initialized:
            self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
