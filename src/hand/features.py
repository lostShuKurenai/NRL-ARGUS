"""Hand landmark coordinate extraction, topology connections, and normalization.

Coordinate Conventions:
- Raw MediaPipe HandLandmarker coordinates:
  - 21 landmarks ordered per MediaPipe canonical hand topology (0 = WRIST,
    1-4 = THUMB, 5-8 = INDEX, 9-12 = MIDDLE, 13-16 = RING, 17-20 = PINKY).
  - `x` and `y`: normalized to [0.0, 1.0] in top-left-origin image coordinates
    (`x` increases rightwards, `y` increases downwards).
  - `z`: landmark depth with origin at the wrist (landmark 0), roughly scaled
    to the same magnitude as `x` (more negative = closer to the camera).
- Normalized feature vector (`normalize_hand_landmarks`):
  - 1D `np.float32` array of length 63 (`[x0, y0, z0, ..., x20, y20, z20]`).
  - Translation-invariant: wrist (landmark 0) shifted to `(0.0, 0.0, 0.0)`.
  - Scale-invariant: divided by the maximum Euclidean (L2) distance of any
    landmark from the wrist.
  - Safety invariant: degenerate/zero-scale landmarks are rejected (`ValueError`),
    and all-zero vectors are never valid feature vectors.
"""

from typing import Any, Sequence, Tuple
import numpy as np

NUM_HAND_LANDMARKS = 21
LANDMARK_DIMS = 3
HAND_FEATURE_DIM = NUM_HAND_LANDMARKS * LANDMARK_DIMS
WRIST_LANDMARK_INDEX = 0
MIN_SCALE_EPS = 1e-6

# Canonical 21 connections matching mediapipe.tasks.python.vision.HandLandmarksConnections.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def extract_landmark_array(landmarks: Any) -> np.ndarray:
    """Convert 21 MediaPipe landmarks or array-like points to a (21, 3) float32 array."""
    if landmarks is None or isinstance(landmarks, (bool, str, bytes)):
        raise ValueError("landmarks must be a sequence or array of 21 3D points")

    if isinstance(landmarks, np.ndarray):
        if landmarks.dtype == np.bool_ or not np.issubdtype(landmarks.dtype, np.number):
            raise ValueError(f"Unsupported landmark ndarray dtype: {landmarks.dtype}")
        coords = np.asarray(landmarks, dtype=np.float32)
    else:
        if not isinstance(landmarks, Sequence):
            landmarks = list(landmarks)
        if len(landmarks) != NUM_HAND_LANDMARKS:
            raise ValueError(
                f"Expected {NUM_HAND_LANDMARKS} hand landmarks, got {len(landmarks)}"
            )
        first = landmarks[0]
        if hasattr(first, "x") and hasattr(first, "y") and hasattr(first, "z"):
            coords = np.array(
                [[float(lm.x), float(lm.y), float(lm.z)] for lm in landmarks],
                dtype=np.float32,
            )
        else:
            coords = np.asarray(landmarks, dtype=np.float32)

    if coords.shape != (NUM_HAND_LANDMARKS, LANDMARK_DIMS):
        raise ValueError(
            f"Expected landmark array shape {(NUM_HAND_LANDMARKS, LANDMARK_DIMS)}, "
            f"got {coords.shape}"
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("Hand landmarks contain non-finite (NaN/Inf) values")
    return coords


def normalize_hand_landmarks(landmarks: Any) -> np.ndarray:
    """Translate landmarks to wrist origin and scale by max Euclidean wrist distance.

    Raises ValueError on invalid shapes, non-finite coordinates, or degenerate
    zero-scale samples so zero vectors cannot enter downstream classifiers.
    """
    coords = extract_landmark_array(landmarks)
    wrist = coords[WRIST_LANDMARK_INDEX]
    shifted = coords - wrist

    distances = np.linalg.norm(shifted, axis=1)
    max_distance = float(np.max(distances))
    if not np.isfinite(max_distance) or max_distance <= MIN_SCALE_EPS:
        raise ValueError(
            f"Degenerate or zero-scale hand landmarks (max_distance={max_distance})"
        )

    normalized = (shifted / max_distance).astype(np.float32).reshape(HAND_FEATURE_DIM)
    if not is_valid_normalized_feature(normalized):
        raise ValueError("Normalized feature vector failed validity invariants")
    return normalized


def is_valid_normalized_feature(features: Any) -> bool:
    """Validate that a feature vector is finite, 63D, wrist-centered, and non-zero."""
    if not isinstance(features, np.ndarray):
        return False
    if features.shape != (HAND_FEATURE_DIM,):
        return False
    if not np.issubdtype(features.dtype, np.floating):
        return False
    if not np.all(np.isfinite(features)):
        return False
    if float(np.linalg.norm(features)) <= MIN_SCALE_EPS:
        return False
    if not np.allclose(features[:LANDMARK_DIMS], 0.0, atol=1e-5):
        return False
    return True
