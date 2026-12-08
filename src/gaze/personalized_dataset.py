"""Personalized eye-gaze numerical dataset storage, quality filtering & session-held-out eval."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    IndependentXYRidgeCalibrator,
    LearnedScreenCalibrator,
    LinearRidgeScreenCalibrator,
    RidgeScreenCalibrator,
    evaluate_four_quadrant_reliability,
    evaluate_screen_calibrator,
)

TWENTY_FIVE_POINT_SCREEN_TARGETS: Tuple[Tuple[str, float, float], ...] = tuple(
    (f"P25_{r}_{c}", round(x, 3), round(y, 3))
    for r, y in enumerate((0.10, 0.30, 0.50, 0.70, 0.90))
    for c, x in enumerate((0.10, 0.30, 0.50, 0.70, 0.90))
)

DEFAULT_PERSONALIZED_GAZE_DIR = Path("data/personalized_gaze")


@dataclass(frozen=True)
class PersonalizedGazeSample:
    """Single numerical eye+head sample collected during guided screen target fixation."""

    participant_id: str
    session_id: str
    split_role: str  # "fit" or "val"
    target_name: str
    target_x: float
    target_y: float
    iris_rel_x: float
    iris_rel_y: float
    left_ear: float
    right_ear: float
    head_yaw_rad: float
    head_pitch_rad: float
    head_roll_rad: float
    backend: str
    backend_yaw_rad: float
    backend_pitch_rad: float
    timestamp_s: float
    checkpoint_sha256: str = "geometric"
    ds_cnn_features: Optional[List[float]] = None

    def to_feature_7d(self) -> np.ndarray:
        return np.array(
            [
                self.backend_yaw_rad,
                self.backend_pitch_rad,
                self.iris_rel_x,
                self.iris_rel_y,
                self.head_yaw_rad,
                self.head_pitch_rad,
                self.head_roll_rad,
            ],
            dtype=np.float32,
        )

    def to_feature_hybrid_ds_cnn(self) -> np.ndarray:
        """Return iris+head+angle 7D concatenated with compact frozen DS-CNN features when recorded."""
        base = self.to_feature_7d()
        if self.ds_cnn_features:
            return np.concatenate((base, np.asarray(self.ds_cnn_features, dtype=np.float32)))
        return base

    def to_feature_2d(self) -> np.ndarray:
        return np.array([self.backend_yaw_rad, self.backend_pitch_rad], dtype=np.float32)


def compress_encoder_embedding(emb: Optional[np.ndarray], out_dim: int = 16) -> Optional[List[float]]:
    """Deterministically block-average a 288D frozen DS-CNN embedding into compact `out_dim` floats."""
    if emb is None:
        return None
    arr = np.asarray(emb, dtype=np.float32).ravel()
    if len(arr) < out_dim:
        return [round(float(x), 5) for x in arr]
    chunks = np.array_split(arr, out_dim)
    return [round(float(np.mean(c)), 5) for c in chunks]


def get_grid_targets(num_points: int) -> Tuple[Tuple[str, float, float], ...]:
    """Return 9, 16, or 25-point target coordinates."""
    if num_points == 9:
        return NINE_POINT_SCREEN_TARGETS
    if num_points == 16:
        return SIXTEEN_POINT_SCREEN_TARGETS
    if num_points == 25:
        return TWENTY_FIVE_POINT_SCREEN_TARGETS
    raise ValueError(f"Unsupported grid size {num_points}; expected 9, 16, or 25")


def build_randomized_target_schedule(
    num_points: int = 16,
    *,
    repeats: int = 2,
    include_validation: bool = True,
    seed: int = 42,
) -> List[Tuple[str, str, float, float]]:
    """Build repeated, randomized schedule of `(split_role, target_name, tx, ty)` presentations."""
    rng = random.Random(seed)
    grid = list(get_grid_targets(num_points))
    fit_items: List[Tuple[str, str, float, float]] = []
    for _ in range(max(1, int(repeats))):
        block = [("fit", n, x, y) for (n, x, y) in grid]
        rng.shuffle(block)
        fit_items.extend(block)

    if not include_validation:
        return fit_items
    val_items = [("val", n, x, y) for (n, x, y) in INDEPENDENT_VALIDATION_TARGETS]
    rng.shuffle(val_items)
    return fit_items + val_items


def check_sample_quality(
    geom: Optional[EyeGeometryFeatures],
    *,
    eye_state: EyeState,
    prev_vec: Optional[Tuple[float, float, float, float]] = None,
    min_ear: float = 0.20,
    max_head_yaw_rad: float = 0.35,
    max_head_pitch_rad: float = 0.30,
    max_head_roll_rad: float = 0.30,
    duplicate_eps: float = 0.0020,
) -> Tuple[bool, str, Optional[Tuple[float, float, float, float]]]:
    """Validate eye tracking quality, pose bounds, blinks & suppress near-duplicates."""
    if eye_state != EyeState.OPEN:
        return False, f"blink_or_closed:{eye_state.value}", prev_vec
    if geom is None or not geom.valid or geom.iris_rel_x is None or geom.iris_rel_y is None:
        return False, "invalid_eye_geometry", prev_vec
    if geom.partial_occlusion:
        return False, "partial_occlusion", prev_vec
    if geom.mean_ear is not None and geom.mean_ear < min_ear:
        return False, f"low_ear:{geom.mean_ear:.3f}", prev_vec
    if abs(geom.head_yaw_rad) > max_head_yaw_rad:
        return False, f"excess_head_yaw:{math.degrees(geom.head_yaw_rad):+.1f}deg", prev_vec
    if abs(geom.head_pitch_rad) > max_head_pitch_rad:
        return False, f"excess_head_pitch:{math.degrees(geom.head_pitch_rad):+.1f}deg", prev_vec
    if abs(getattr(geom, "head_roll_rad", 0.0)) > max_head_roll_rad:
        return False, f"excess_head_roll:{math.degrees(getattr(geom, 'head_roll_rad', 0.0)):+.1f}deg", prev_vec

    cur_vec = (
        float(geom.iris_rel_x),
        float(geom.iris_rel_y),
        float(geom.head_yaw_rad),
        float(geom.head_pitch_rad),
    )
    if prev_vec is not None:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(cur_vec, prev_vec)))
        if dist < duplicate_eps:
            return False, "near_duplicate_frame", prev_vec
    return True, "accepted", cur_vec


def save_personalized_samples_jsonl(path: Path, samples: Sequence[PersonalizedGazeSample]) -> None:
    """Save numerical gaze calibration/training samples to JSONL (zero images saved)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(s)) for s in samples]
    out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def load_personalized_sessions(
    root_dir: Path = DEFAULT_PERSONALIZED_GAZE_DIR,
    *,
    participant_id: Optional[str] = None,
) -> List[PersonalizedGazeSample]:
    """Load all JSONL personalized gaze samples for one or all participants."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    pattern = f"{participant_id}/*.jsonl" if participant_id else "*/*.jsonl"
    out: List[PersonalizedGazeSample] = []
    for p in sorted(root.glob(pattern)):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(PersonalizedGazeSample(**d))
    return out


def evaluate_personalized_gaze_sessions(
    samples: Sequence[PersonalizedGazeSample],
    *,
    feature_mode: str = "7d",
    display_size: Tuple[int, int] = (1200, 900),
) -> Dict[str, Any]:
    """Compare Linear Ridge, Poly Ridge, and PyTorch MLP on validation & held-out sessions."""
    if not samples:
        return {"error": "no_samples", "sample_count": 0}

    def feat(s: PersonalizedGazeSample) -> np.ndarray:
        if feature_mode == "hybrid_ds_cnn":
            return s.to_feature_hybrid_ds_cnn()
        return s.to_feature_7d() if feature_mode == "7d" else s.to_feature_2d()

    fit_samples = [s for s in samples if s.split_role == "fit"]
    val_samples = [s for s in samples if s.split_role == "val"]
    sessions = sorted({s.session_id for s in samples})

    report: Dict[str, Any] = {
        "sample_count": len(samples),
        "fit_samples": len(fit_samples),
        "val_samples": len(val_samples),
        "sessions": sessions,
        "feature_mode": feature_mode,
        "independent_target_comparison": None,
        "session_held_out_comparison": None,
    }

    def _run_models(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray) -> Dict[str, Any]:
        models: Dict[str, Any] = {
            "linear_ridge": LinearRidgeScreenCalibrator(alpha=5e-2).fit(X_tr, y_tr),
            "independent_xy_ridge": IndependentXYRidgeCalibrator().fit(X_tr, y_tr),
            "poly_ridge": RidgeScreenCalibrator(alpha=5e-2).fit(X_tr, y_tr),
        }
        if len(X_tr) >= 24:
            models["pytorch_mlp"] = LearnedScreenCalibrator().fit(X_tr, y_tr)
        out_m: Dict[str, Any] = {}
        for name, m in models.items():
            em = evaluate_screen_calibrator(name, m, X_ev, y_ev, display_size=display_size)
            _, q_ok, q_acc = evaluate_four_quadrant_reliability(m, X_ev, y_ev)
            out_m[name] = {
                "rmse_norm": em.screen_rmse_norm,
                "horizontal_rmse_norm": em.horizontal_rmse_norm,
                "vertical_rmse_norm": em.vertical_rmse_norm,
                "rmse_px": em.screen_rmse_px,
                "angular_error_deg": em.estimated_angular_error_deg,
                "hit_rate": em.selection_success_rate,
                "recommended_mode": em.recommended_mode,
                "quadrant_accuracy": q_acc,
                "quadrant_reliable": q_ok,
            }
        if "pytorch_mlp" not in models:
            out_m["pytorch_mlp"] = {"status": f"SKIPPED_INSUFFICIENT_DATA(n={len(X_tr)}<24)"}
        return out_m

    if fit_samples and val_samples:
        X_tr = np.stack([feat(s) for s in fit_samples])
        y_tr = np.array([[s.target_x, s.target_y] for s in fit_samples], dtype=np.float32)
        X_ev = np.stack([feat(s) for s in val_samples])
        y_ev = np.array([[s.target_x, s.target_y] for s in val_samples], dtype=np.float32)
        report["independent_target_comparison"] = _run_models(X_tr, y_tr, X_ev, y_ev)

    if len(sessions) >= 2:
        held_out = sessions[-1]
        tr_s = [s for s in samples if s.session_id != held_out]
        ev_s = [s for s in samples if s.session_id == held_out]
        if tr_s and ev_s:
            X_tr = np.stack([feat(s) for s in tr_s])
            y_tr = np.array([[s.target_x, s.target_y] for s in tr_s], dtype=np.float32)
            X_ev = np.stack([feat(s) for s in ev_s])
            y_ev = np.array([[s.target_x, s.target_y] for s in ev_s], dtype=np.float32)
            report["session_held_out_comparison"] = {
                "train_sessions": sessions[:-1],
                "held_out_session": held_out,
                "models": _run_models(X_tr, y_tr, X_ev, y_ev),
            }

    return report
