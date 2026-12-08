"""Versioned geometric hand feature engineering (63D baseline, 84D, and 86D schemas).

Coordinate & Mirroring Conventions:
- Unmirrored BGR camera frames (`camera_mirrored=False`).
- User-relative directions: because the webcam faces the user without mirroring,
  the user's physical LEFT points toward +x (right side of raw image), and the
  user's physical RIGHT points toward -x (left side of raw image).
- Direction preservation: NO rotation normalization is applied, preserving the
  distinction between POINT_UP, POINT_DOWN, POINT_LEFT, and POINT_RIGHT.
"""

from typing import Any, Optional, Tuple
import numpy as np

from src.hand.features import (
    HAND_FEATURE_DIM,
    MIN_SCALE_EPS,
    WRIST_LANDMARK_INDEX,
    extract_landmark_array,
    normalize_hand_landmarks,
)

SCHEMA_V1_63D = "v1_wrist_l2_63d"
SCHEMA_V2_GEOM_84D = "v2_isotropic_geom_84d"
SCHEMA_V2_GEOM_HANDEDNESS_86D = "v2_isotropic_geom_86d"
SCHEMA_V3_FLEX_GEOM_104D = "v3_isotropic_flex_geom_104d"

FEATURE_DIMS_BY_SCHEMA = {
    SCHEMA_V1_63D: 63,
    SCHEMA_V2_GEOM_84D: 84,
    SCHEMA_V2_GEOM_HANDEDNESS_86D: 86,
    SCHEMA_V3_FLEX_GEOM_104D: 104,
}

FINGERTIP_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20)
PALM_MCP_INDICES: Tuple[int, ...] = (5, 9, 13, 17)
MCP_FLEX_CHAINS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),    # Thumb CMC/MCP
    (0, 5, 6),    # Index MCP
    (0, 9, 10),   # Middle MCP
    (0, 13, 14),  # Ring MCP
    (0, 17, 18),  # Pinky MCP
)
TIP_TO_MCP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 4),
    (5, 8),
    (9, 12),
    (13, 16),
    (17, 20),
)
FINGER_CHAINS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),      # Thumb
    (5, 6, 7, 8),      # Index
    (9, 10, 11, 12),   # Middle
    (13, 14, 15, 16),  # Ring
    (17, 18, 19, 20),  # Pinky
)


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= MIN_SCALE_EPS:
        return np.zeros(3, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _joint_cosine(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Cosine of angle at joint `b` between segments `b->a` and `b->c`."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= MIN_SCALE_EPS or n2 <= MIN_SCALE_EPS:
        return 0.0
    cos_val = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.clip(cos_val, -1.0, 1.0))


def encode_handedness(handedness: Optional[str]) -> np.ndarray:
    """Encode MediaPipe handedness as 2D one-hot [is_left, is_right]."""
    if handedness == "Left":
        return np.array([1.0, 0.0], dtype=np.float32)
    if handedness == "Right":
        return np.array([0.0, 1.0], dtype=np.float32)
    return np.array([0.0, 0.0], dtype=np.float32)


def compute_84d_geometry_features(
    landmarks: Any,
    *,
    image_width: int = 640,
    image_height: int = 480,
) -> np.ndarray:
    """Compute 84D aspect-corrected geometric hand features (direction-preserving)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")

    raw = extract_landmark_array(landmarks)
    aspect_y = float(image_height) / float(image_width)
    iso = raw.copy()
    iso[:, 1] *= aspect_y

    wrist = iso[WRIST_LANDMARK_INDEX]
    shifted = iso - wrist
    distances = np.linalg.norm(shifted, axis=1)
    max_dist = float(np.max(distances))
    if not np.isfinite(max_dist) or max_dist <= MIN_SCALE_EPS:
        raise ValueError(f"Degenerate or zero-scale landmarks (max_distance={max_dist})")

    norm_coords = (shifted / max_dist).astype(np.float32)
    flat_63 = norm_coords.reshape(HAND_FEATURE_DIM)

    # 5 normalized fingertip-to-wrist distances
    tip_dists = np.array(
        [float(np.linalg.norm(norm_coords[idx])) for idx in FINGERTIP_INDICES],
        dtype=np.float32,
    )

    # 10 finger joint flexion cosines (2 interior joints per finger x 5 fingers)
    cosines = []
    for j0, j1, j2, j3 in FINGER_CHAINS:
        cosines.append(_joint_cosine(norm_coords[j0], norm_coords[j1], norm_coords[j2]))
        cosines.append(_joint_cosine(norm_coords[j1], norm_coords[j2], norm_coords[j3]))
    joint_cos = np.array(cosines, dtype=np.float32)

    # 3D index finger pointing direction (MCP 5 -> TIP 8)
    index_dir = _unit_vector(norm_coords[8] - norm_coords[5])

    # 3D palm normal vector (index MCP 5 x pinky MCP 17 relative to wrist 0)
    palm_normal = _unit_vector(np.cross(norm_coords[5], norm_coords[17]))

    vec = np.concatenate([flat_63, tip_dists, joint_cos, index_dir, palm_normal]).astype(np.float32)
    if vec.shape != (84,) or not np.all(np.isfinite(vec)):
        raise ValueError("Computed 84D feature vector failed shape/finiteness check")
    return vec


def compute_86d_features(
    landmarks: Any,
    *,
    handedness: Optional[str] = None,
    image_width: int = 640,
    image_height: int = 480,
) -> np.ndarray:
    """Compute 86D features: 84D geometry + 2D handedness encoding."""
    geom_84 = compute_84d_geometry_features(
        landmarks,
        image_width=image_width,
        image_height=image_height,
    )
    hand_2 = encode_handedness(handedness)
    vec = np.concatenate([geom_84, hand_2]).astype(np.float32)
    if vec.shape != (86,) or not np.all(np.isfinite(vec)):
        raise ValueError("Computed 86D feature vector failed shape/finiteness check")
    return vec


def compute_104d_flex_geometry_features(
    landmarks: Any,
    *,
    image_width: int = 640,
    image_height: int = 480,
) -> np.ndarray:
    """Compute 104D aspect-corrected geometric features with palm-anchored flexion & spread."""
    geom_84 = compute_84d_geometry_features(
        landmarks,
        image_width=image_width,
        image_height=image_height,
    )
    raw = extract_landmark_array(landmarks)
    aspect_y = float(image_height) / float(image_width)
    iso = raw.copy()
    iso[:, 1] *= aspect_y
    shifted = iso - iso[WRIST_LANDMARK_INDEX]

    palm_scale = float(np.mean([np.linalg.norm(shifted[idx]) for idx in PALM_MCP_INDICES]))
    if not np.isfinite(palm_scale) or palm_scale <= MIN_SCALE_EPS:
        palm_scale = float(np.max(np.linalg.norm(shifted, axis=1)))
    if not np.isfinite(palm_scale) or palm_scale <= MIN_SCALE_EPS:
        raise ValueError(f"Degenerate palm scale ({palm_scale})")

    # 5 MCP/CMC knuckle flexion cosines (wrist -> MCP -> PIP)
    mcp_cos = np.array(
        [_joint_cosine(shifted[a], shifted[b], shifted[c]) for a, b, c in MCP_FLEX_CHAINS],
        dtype=np.float32,
    )

    # 5 palm-anchored fingertip-to-wrist ratios (avoids closed-fist max_dist blow-up)
    palm_tip_ratios = np.array(
        [float(np.linalg.norm(shifted[tip])) / palm_scale for tip in FINGERTIP_INDICES],
        dtype=np.float32,
    )

    # 5 palm-anchored fingertip-to-MCP extension distances
    tip_mcp_dists = np.array(
        [float(np.linalg.norm(shifted[tip] - shifted[mcp])) / palm_scale for mcp, tip in TIP_TO_MCP_PAIRS],
        dtype=np.float32,
    )

    # 4 adjacent fingertip spread distances + 1 thumb-to-pinky-MCP opposition ratio
    adj_spread = np.array(
        [
            float(np.linalg.norm(shifted[FINGERTIP_INDICES[i + 1]] - shifted[FINGERTIP_INDICES[i]]))
            / palm_scale
            for i in range(len(FINGERTIP_INDICES) - 1)
        ],
        dtype=np.float32,
    )
    thumb_pinky_ratio = np.array(
        [float(np.linalg.norm(shifted[4] - shifted[17])) / palm_scale],
        dtype=np.float32,
    )

    vec = np.concatenate(
        [geom_84, mcp_cos, palm_tip_ratios, tip_mcp_dists, adj_spread, thumb_pinky_ratio]
    ).astype(np.float32)
    if vec.shape != (104,) or not np.all(np.isfinite(vec)):
        raise ValueError("Computed 104D feature vector failed shape/finiteness check")
    return vec


def extract_feature_vector(
    landmarks: Any,
    schema_version: str = SCHEMA_V1_63D,
    *,
    handedness: Optional[str] = None,
    image_width: int = 640,
    image_height: int = 480,
) -> np.ndarray:
    """Extract a validated feature vector matching the requested schema version."""
    if schema_version == SCHEMA_V1_63D:
        return normalize_hand_landmarks(landmarks)
    if schema_version == SCHEMA_V2_GEOM_84D:
        return compute_84d_geometry_features(
            landmarks,
            image_width=image_width,
            image_height=image_height,
        )
    if schema_version == SCHEMA_V2_GEOM_HANDEDNESS_86D:
        return compute_86d_features(
            landmarks,
            handedness=handedness,
            image_width=image_width,
            image_height=image_height,
        )
    if schema_version == SCHEMA_V3_FLEX_GEOM_104D:
        return compute_104d_flex_geometry_features(
            landmarks,
            image_width=image_width,
            image_height=image_height,
        )
    raise ValueError(f"Unsupported feature schema version: {schema_version!r}")
