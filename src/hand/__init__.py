"""Hand gesture recognition interfaces, landmark features, vocabulary, and MediaPipe extractor."""

from .base import HandGestureLabel, HandPrediction, HandRecognizer
from .features import (
    HAND_CONNECTIONS,
    HAND_FEATURE_DIM,
    NUM_HAND_LANDMARKS,
    extract_landmark_array,
    is_valid_normalized_feature,
    normalize_hand_landmarks,
)
from .mediapipe_landmarker import (
    DEFAULT_HAND_MODEL_PATH,
    HandLandmarkerConfig,
    HandLandmarkResult,
    MediaPipeHandLandmarker,
)
from .vocabulary import (
    DEFAULT_VOCABULARY_PATH,
    GestureSpecEntry,
    GestureVocabularySpec,
    load_gesture_vocabulary,
)

from .model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH

__all__ = [
    "DEFAULT_HAND_MODEL_PATH",
    "DEFAULT_SELECTED_CHECKPOINT_PATH",
    "DEFAULT_V2_SELECTED_CHECKPOINT_PATH",
    "DEFAULT_VOCABULARY_PATH",
    "GestureSpecEntry",
    "GestureVocabularySpec",
    "HAND_CONNECTIONS",
    "HAND_FEATURE_DIM",
    "HandGestureLabel",
    "HandLandmarkerConfig",
    "HandLandmarkResult",
    "HandPrediction",
    "HandRecognizer",
    "MediaPipeHandLandmarker",
    "NUM_HAND_LANDMARKS",
    "extract_landmark_array",
    "is_valid_normalized_feature",
    "load_gesture_vocabulary",
    "normalize_hand_landmarks",
]