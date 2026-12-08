"""Personalized Calibration V5: adaptive target refinement, quick camera-shift offset, and cross-session validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.gaze.calibration import CURRENT_GAZE_CALIBRATION_SCHEMA
from src.gaze.screen_calibration import (
    FIVE_POINT_SCREEN_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    aggregate_calibration_samples,
    compare_screen_calibrators,
    evaluate_screen_calibrator,
    get_screen_calibration_targets,
)
from src.gaze.screen_estimation import Direct2DScreenEstimator, _group_ids_from_xy

ADAPTIVE_REGION_TARGETS: Dict[str, Tuple[Tuple[str, float, float], ...]] = {
    "TOP_LEFT": (("ADAPT_TL1", 0.14, 0.14), ("ADAPT_TL2", 0.30, 0.22)),
    "TOP_RIGHT": (("ADAPT_TR1", 0.86, 0.14), ("ADAPT_TR2", 0.70, 0.22)),
    "BOTTOM_LEFT": (("ADAPT_BL1", 0.14, 0.86), ("ADAPT_BL2", 0.30, 0.78)),
    "BOTTOM_RIGHT": (("ADAPT_BR1", 0.86, 0.86), ("ADAPT_BR2", 0.70, 0.78)),
}


class QuickOffsetRecalibrator:
    """Wraps a frozen calibrated regressor with a fast 3-5 point linear XY shift/scale adaptation."""

    calibrator_type = "quick_offset_recalibrator"

    def __init__(self, base_calibrator: Any) -> None:
        self.base_calibrator = base_calibrator
        self.scale_xy: np.ndarray = np.array([1.0, 1.0], dtype=np.float64)
        self.offset_xy: np.ndarray = np.array([0.0, 0.0], dtype=np.float64)
        self.input_dim: int = int(getattr(base_calibrator, "input_dim", 2))
        self.schema_version: str = str(getattr(base_calibrator, "schema_version", CURRENT_GAZE_CALIBRATION_SCHEMA))
        self.gaze_backend: str = str(getattr(base_calibrator, "gaze_backend", "geometric"))

    @property
    def is_fitted(self) -> bool:
        return bool(self.base_calibrator is not None and getattr(self.base_calibrator, "is_fitted", True))

    def fit_anchors(self, anchor_features: np.ndarray, anchor_targets_xy: np.ndarray) -> "QuickOffsetRecalibrator":
        feats = np.asarray(anchor_features, dtype=np.float64)
        tgts = np.asarray(anchor_targets_xy, dtype=np.float64)
        if len(feats) < 3 or len(feats) != len(tgts):
            raise ValueError("QuickOffsetRecalibrator requires >= 3 paired anchor samples")
        base_preds = np.asarray(self.base_calibrator.predict(feats), dtype=np.float64)
        for axis in (0, 1):
            bx = base_preds[:, axis]
            tx = tgts[:, axis]
            if float(np.std(bx)) < 0.05:
                self.scale_xy[axis] = 1.0
                self.offset_xy[axis] = float(np.mean(tx - bx))
            else:
                # L2-shrunk 1D affine recalibration keeping scale close to 1.0
                design = np.column_stack((bx, np.ones_like(bx)))
                prior = np.array([1.0, 0.0], dtype=np.float64)
                reg = np.diag([0.5, 0.05])
                theta = np.linalg.solve(design.T @ design + reg, design.T @ tx + reg @ prior)
                self.scale_xy[axis] = float(np.clip(theta[0], 0.65, 1.45))
                self.offset_xy[axis] = float(np.clip(theta[1], -0.35, 0.35))
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        preds = np.asarray(self.base_calibrator.predict(features), dtype=np.float64)
        adj = preds * self.scale_xy[None, :] + self.offset_xy[None, :]
        return np.clip(adj, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibrator_type": self.calibrator_type,
            "schema_version": self.schema_version,
            "gaze_backend": self.gaze_backend,
            "input_dim": int(self.input_dim),
            "scale_xy": self.scale_xy.tolist(),
            "offset_xy": self.offset_xy.tolist(),
            "base_payload": self.base_calibrator.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "QuickOffsetRecalibrator":
        from src.gaze.screen_calibration import (
            IndependentXYRidgeCalibrator,
            LearnedScreenCalibrator,
            LinearRidgeScreenCalibrator,
            ResidualPersonalizedCalibrator,
            RidgeScreenCalibrator,
            RobustHuberScreenCalibrator,
        )

        bp = payload["base_payload"]
        bt = str(bp.get("calibrator_type", ""))
        cls_map = {
            "linear_ridge": LinearRidgeScreenCalibrator,
            "ridge_regression": RidgeScreenCalibrator,
            "robust_regression": RobustHuberScreenCalibrator,
            "independent_xy_ridge": IndependentXYRidgeCalibrator,
            "residual_personalization": ResidualPersonalizedCalibrator,
            "learned_calibration_layer": LearnedScreenCalibrator,
        }
        base_obj = cls_map[bt].from_dict(bp)
        obj = cls(base_obj)
        obj.scale_xy = np.asarray(payload["scale_xy"], dtype=np.float64)
        obj.offset_xy = np.asarray(payload["offset_xy"], dtype=np.float64)
        obj.input_dim = int(payload.get("input_dim", base_obj.input_dim))
        obj.schema_version = str(payload.get("schema_version", CURRENT_GAZE_CALIBRATION_SCHEMA))
        obj.gaze_backend = str(payload.get("gaze_backend", "geometric"))
        return obj


def select_adaptive_refinement_targets(
    per_region_error: Optional[Dict[str, float]],
    *,
    error_threshold: float = 0.085,
    max_targets: int = 4,
) -> Tuple[Tuple[str, float, float], ...]:
    """Generate targeted additional calibration points in high-error screen regions."""
    if not per_region_error:
        return ()
    ordered = sorted(per_region_error.items(), key=lambda kv: kv[1], reverse=True)
    extra: List[Tuple[str, float, float]] = []
    for region, err in ordered:
        if err > float(error_threshold):
            for pt in ADAPTIVE_REGION_TARGETS.get(region, ()):
                extra.append(pt)
                if len(extra) >= int(max_targets):
                    return tuple(extra)
    return tuple(extra)


def explain_calibration_outcome(
    best_metrics: Any,
    *,
    diversity_reasons: Sequence[str] = (),
    fit_outliers_rejected: int = 0,
    val_outliers_rejected: int = 0,
) -> Tuple[str, ...]:
    """Produce explicit, human-understandable axis & region diagnostics for any calibration outcome."""
    reasons: List[str] = [str(r) for r in diversity_reasons]
    h_err = float(getattr(best_metrics, "horizontal_rmse_norm", 0.0))
    v_err = float(getattr(best_metrics, "vertical_rmse_norm", 0.0))
    tot = float(getattr(best_metrics, "screen_rmse_norm", 0.0))
    if v_err > 0.10:
        reasons.append(f"high_vertical_rmse({v_err:.3f}>0.100): vertical eye signal compressed; try larger lighting or Horizontal2 mode")
    if h_err > 0.08:
        reasons.append(f"elevated_horizontal_rmse({h_err:.3f}>0.080): keep head centered and fixate targets steadily")
    if tot <= 0.070:
        reasons.append(f"continuous_cursor_target_met(RMSE={tot:.3f}<=0.070)")
    per_reg = getattr(best_metrics, "per_region_error", None) or {}
    weak_regs = [f"{r}={e:.3f}" for r, e in per_reg.items() if e > 0.10]
    if weak_regs:
        reasons.append(f"high_error_regions({', '.join(weak_regs)}): adaptive refinement targets recommended")
    if fit_outliers_rejected > 0 or val_outliers_rejected > 0:
        reasons.append(f"robust_outliers_trimmed(fit={fit_outliers_rejected},val={val_outliers_rejected})")
    return tuple(dict.fromkeys(reasons))


def run_personalized_calibration_v5(
    fit_features: np.ndarray,
    fit_xy: np.ndarray,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    gaze_backend: str = "geometric",
    display_size: Tuple[int, int] = (1200, 900),
    base_embeddings: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compare Regression family + optional frozen DS-CNN embedding residual on target-disjoint validation."""
    comp = compare_screen_calibrators(
        fit_features,
        fit_xy,
        val_features,
        val_xy,
        display_size=display_size,
        filter_outliers=True,
        gaze_backend=gaze_backend,
    )
    best_m = comp["best_metrics"]

    # Optional combined frozen DS-CNN embedding + geometric residual evaluation
    combined_emb_metrics: Optional[Dict[str, Any]] = None
    if base_embeddings is not None:
        fit_emb, val_emb = base_embeddings
        if len(fit_emb) == len(fit_features) and len(val_emb) == len(val_features) and len(fit_emb) >= 12:
            fit_ag_f, fit_ag_xy, _ = aggregate_calibration_samples(fit_features, fit_xy)
            val_ag_f, val_ag_xy, _ = aggregate_calibration_samples(val_features, val_xy)
            # Match aggregated samples via grouped median embedding per target
            def _group_embeddings(feats_orig: np.ndarray, xy_orig: np.ndarray, emb_orig: np.ndarray, xy_ag: np.ndarray):
                g_map: Dict[Tuple[float, float], List[int]] = {}
                for idx, (x, y) in enumerate(xy_orig):
                    g_map.setdefault((round(float(x), 4), round(float(y), 4)), []).append(idx)
                kept: List[np.ndarray] = []
                for x, y in xy_ag:
                    idxs = g_map.get((round(float(x), 4), round(float(y), 4)), [0])
                    kept.append(np.median(emb_orig[idxs], axis=0))
                return np.vstack(kept) if len(kept) == len(xy_ag) else emb_orig[: len(xy_ag)]

            if len(fit_ag_f) >= 9 and len(val_ag_f) >= 4:
                f_emb_m = _group_embeddings(fit_features, fit_xy, fit_emb, fit_ag_xy)
                v_emb_m = _group_embeddings(val_features, val_xy, val_emb, val_ag_xy)
                comb_est = Direct2DScreenEstimator(mode="frozen_encoder_residual").fit(
                    f_emb_m, fit_ag_xy, base_angles=fit_ag_f
                )
                preds_emb = comb_est.predict(v_emb_m, base_angles=val_ag_f)
                err = preds_emb - val_ag_xy
                combined_emb_metrics = {
                    "mode": "frozen_dscnn_embedding_plus_geom",
                    "rmse_norm": round(float(np.sqrt(np.mean(np.sum(err * err, axis=1)))), 5),
                    "horizontal_rmse_norm": round(float(np.sqrt(np.mean(err[:, 0] ** 2))), 5),
                    "vertical_rmse_norm": round(float(np.sqrt(np.mean(err[:, 1] ** 2))), 5),
                    "selected_alphas": list(comb_est.selected_alphas),
                }

    adaptive_targets = select_adaptive_refinement_targets(best_m.per_region_error)
    explanations = explain_calibration_outcome(
        best_m,
        fit_outliers_rejected=comp["outliers_rejected_fit"],
        val_outliers_rejected=comp["outliers_rejected_val"],
    )

    candidate_table = {}
    for key_lbl, m_key in (
        ("linear_ridge", "linear_ridge_metrics"),
        ("independent_xy_ridge", "independent_xy_metrics"),
        ("ridge_regression", "ridge_metrics"),
        ("robust_regression", "robust_metrics"),
        ("residual_personalization", "residual_metrics"),
        ("learned_calibration_layer", "learned_metrics"),
    ):
        m_obj = comp[m_key]
        candidate_table[key_lbl] = {
            "screen_rmse_norm": m_obj.screen_rmse_norm,
            "horizontal_rmse_norm": m_obj.horizontal_rmse_norm,
            "vertical_rmse_norm": m_obj.vertical_rmse_norm,
            "recommended_mode": m_obj.recommended_mode,
        }

    return {
        **comp,
        "candidate_comparison": candidate_table,
        "combined_embedding_residual": combined_emb_metrics,
        "adaptive_refinement_targets": [list(pt) for pt in adaptive_targets],
        "failure_explanations": list(explanations),
    }


def evaluate_grid_densities_v5(
    sampler_fn: Any,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    grid_counts: Tuple[int, ...] = (9, 16, 25),
    gaze_backend: str = "geometric",
    display_size: Tuple[int, int] = (1200, 900),
) -> Dict[str, Any]:
    """Compare 9, 16, and 25-point target grids cleanly on shared independent validation targets."""
    comparisons: Dict[str, Any] = {}
    for n_pts in grid_counts:
        grid = get_screen_calibration_targets(int(n_pts), randomize=True, seed=100 + int(n_pts))
        f_fit, xy_fit = sampler_fn(grid)
        v5 = run_personalized_calibration_v5(
            f_fit,
            xy_fit,
            val_features,
            val_xy,
            gaze_backend=gaze_backend,
            display_size=display_size,
        )
        bm = v5["best_metrics"]
        comparisons[f"{int(n_pts)}_point"] = {
            "target_count": int(n_pts),
            "fit_samples": int(len(f_fit)),
            "selected_calibrator": v5["selected_calibrator"],
            "recommended_mode": v5["recommended_mode"],
            "overall_rmse_norm": bm.screen_rmse_norm,
            "horizontal_rmse_norm": bm.horizontal_rmse_norm,
            "vertical_rmse_norm": bm.vertical_rmse_norm,
            "per_region_error": bm.per_region_error,
            "adaptive_refinement_targets": v5["adaptive_refinement_targets"],
            "explanations": v5["failure_explanations"],
            "candidates": v5["candidate_comparison"],
        }
    return comparisons
