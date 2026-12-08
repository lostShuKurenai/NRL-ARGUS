"""P13-E & P13-F Experimental Direct 2D Screen Gaze Estimation & Discrete Target Classification.

Both modules are explicitly marked EXPERIMENTAL and use grouped-by-target cross-validation so
repeated samples on the same calibration target cannot leak across train and validation folds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.gaze.screen_calibration import compute_per_region_error

QUADRANT4_CLASSES: Tuple[str, ...] = ("TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")
HORIZONTAL2_CLASSES: Tuple[str, ...] = ("LEFT", "RIGHT")


@dataclass(frozen=True)
class ScreenPlaneGeometry:
    """Physical camera/display assumptions for the planar gaze-ray intersection baseline."""

    screen_width_cm: float = 34.4
    screen_height_cm: float = 19.4
    viewing_distance_cm: float = 55.0
    camera_offset_x_cm: float = 0.0
    camera_offset_y_cm: float = -10.5  # Webcam mounted above top bezel (screen center is below webcam)
    screen_tilt_rad: float = 0.0


def gaze_ray_screen_intersection_baseline(
    yaw_pitch_rad: np.ndarray,
    *,
    geometry: Optional[ScreenPlaneGeometry] = None,
    clamp: bool = True,
) -> np.ndarray:
    """Intersect continuous `[yaw_rad, pitch_rad]` gaze rays with the known display plane.

    Convention (`+yaw` = viewer looks right, `+pitch` = viewer looks up, webcam at z=0 looking +z):
    Ray vector d = [sin(yaw)*cos(pitch), -sin(pitch), cos(yaw)*cos(pitch)] in screen-aligned coordinates,
    where screen `+x` points right and screen `+y` points downward from top bezel.
    Returns normalized `(x_norm, y_norm)` in `[0, 1]^2` when `clamp=True`.
    """
    geom = geometry or ScreenPlaneGeometry()
    yp = np.asarray(yaw_pitch_rad, dtype=np.float64)
    if yp.ndim == 1:
        yp = yp[None, :]
    yaw = yp[:, 0]
    pitch = yp[:, 1]
    cos_p = np.cos(pitch)
    dx = np.sin(yaw) * cos_p
    dy_down = -np.sin(pitch)  # +pitch looks up -> smaller screen y
    dz = np.maximum(0.15, cos_p * np.cos(yaw))

    # Plane z = viewing_distance_cm (with small tilt approximation)
    t = float(geom.viewing_distance_cm) / dz
    hit_x_cm = t * dx - float(geom.camera_offset_x_cm)
    # Camera sits at (0, camera_offset_y_cm) relative to screen center;
    # screen center is at y_cam = -camera_offset_y_cm (positive downward).
    hit_y_from_center = t * dy_down - (-float(geom.camera_offset_y_cm))

    x_norm = 0.5 + hit_x_cm / max(1e-3, float(geom.screen_width_cm))
    y_norm = 0.5 + hit_y_from_center / max(1e-3, float(geom.screen_height_cm))
    out = np.column_stack((x_norm, y_norm)).astype(np.float32)
    return np.clip(out, 0.0, 1.0) if clamp else out


def _group_ids_from_xy(screen_xy: np.ndarray, precision: int = 2) -> np.ndarray:
    xy = np.asarray(screen_xy, dtype=np.float64)
    mapping: Dict[Tuple[float, float], int] = {}
    groups = np.zeros(len(xy), dtype=np.int64)
    for idx, (x, y) in enumerate(xy):
        key = (round(float(x), precision), round(float(y), precision))
        if key not in mapping:
            mapping[key] = len(mapping)
        groups[idx] = mapping[key]
    return groups


def _solve_ridge_1d(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Solve unpenalized-intercept Ridge regression `(X[:, 0] == 1)` using primal or dual form."""
    n, d = X.shape
    if (d - 1) > n and n > 0:
        Z = X[:, 1:]
        y_mean = float(np.mean(y))
        yc = y - y_mean
        K = Z @ Z.T + float(alpha) * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(K, yc)
        w = Z.T @ dual
        w0 = np.array([y_mean - float(np.mean(Z, axis=0) @ w)], dtype=np.float64)
        return np.concatenate((w0, w))
    reg = float(alpha) * np.eye(d, dtype=np.float64)
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


class Direct2DScreenEstimator:
    """Experimental direct 2D screen `(x, y)` regressor supporting multiple feature inputs.

    Modes:
    - ``geometric_only``: Eye-geometry + head-pose features only.
    - ``neural_angle``: Neural continuous ``[yaw_rad, pitch_rad]``.
    - ``combined_neural_geom``: Neural ``[yaw, pitch]`` + geometric eye/head features.
    - ``frozen_encoder_residual``: Linear base on ``base_angle`` + heavy-L2 residual head on frozen encoder embeddings.
    """

    EXPERIMENTAL_TAG = "EXPERIMENTAL_DIRECT_2D"

    def __init__(self, mode: Literal["geometric_only", "neural_angle", "combined_neural_geom", "frozen_encoder_residual"] = "combined_neural_geom") -> None:
        self.mode = str(mode)
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._base_mean: Optional[np.ndarray] = None
        self._base_std: Optional[np.ndarray] = None
        self._wx: Optional[np.ndarray] = None
        self._wy: Optional[np.ndarray] = None
        self._res_wx: Optional[np.ndarray] = None
        self._res_wy: Optional[np.ndarray] = None
        self.selected_alphas: Tuple[float, float] = (1.0, 1.0)
        self.cv_rmse_norm: float = 1.0

    @property
    def is_fitted(self) -> bool:
        return self._wx is not None and self._wy is not None

    @staticmethod
    def _standardize(arr: np.ndarray, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if mean is None or std is None:
            mean = np.mean(x, axis=0)
            std = np.maximum(np.std(x, axis=0), 1e-6)
        z = (x - mean) / std
        design = np.column_stack((np.ones(len(z), dtype=np.float64), z))
        return design, mean, std

    def fit(
        self,
        features: np.ndarray,
        screen_xy: np.ndarray,
        *,
        base_angles: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> "Direct2DScreenEstimator":
        X = np.asarray(features, dtype=np.float64)
        Y = np.asarray(screen_xy, dtype=np.float64)
        if len(X) < 3:
            raise ValueError("Need at least 3 samples to fit Direct2DScreenEstimator")
        grp = _group_ids_from_xy(Y) if groups is None else np.asarray(groups, dtype=np.int64)
        uniq = np.unique(grp)

        if self.mode == "frozen_encoder_residual":
            base_in = X[:, :2] if base_angles is None else np.asarray(base_angles, dtype=np.float64)
            Xb, bm, bs = self._standardize(base_in)
            self._base_mean, self._base_std = bm, bs
            self._wx = _solve_ridge_1d(Xb, Y[:, 0], 0.25)
            self._wy = _solve_ridge_1d(Xb, Y[:, 1], 0.50)

            base_pred = np.column_stack((Xb @ self._wx, Xb @ self._wy))
            resid_target = Y - base_pred
            alpha_grid = (10.0, 40.0, 120.0, 320.0)
            ax, ay = 120.0, 160.0
            if len(uniq) >= 4:
                best_x, best_y = float("inf"), float("inf")
                for a in alpha_grid:
                    ex, ey = [], []
                    for g in uniq:
                        tr, va = grp != g, grp == g
                        Xb_tr, m_b, s_b = self._standardize(base_in[tr])
                        Xb_va, _, _ = self._standardize(base_in[va], m_b, s_b)
                        bwx = _solve_ridge_1d(Xb_tr, Y[tr, 0], 0.25)
                        bwy = _solve_ridge_1d(Xb_tr, Y[tr, 1], 0.50)
                        Xr_tr, m_r, s_r = self._standardize(X[tr])
                        Xr_va, _, _ = self._standardize(X[va], m_r, s_r)
                        rwx = _solve_ridge_1d(Xr_tr, Y[tr, 0] - Xb_tr @ bwx, a)
                        rwy = _solve_ridge_1d(Xr_tr, Y[tr, 1] - Xb_tr @ bwy, a)
                        px = np.clip(Xb_va @ bwx + Xr_va @ rwx, 0.0, 1.0)
                        py = np.clip(Xb_va @ bwy + Xr_va @ rwy, 0.0, 1.0)
                        ex.extend(((px - Y[va, 0]) ** 2).tolist())
                        ey.extend(((py - Y[va, 1]) ** 2).tolist())
                    mx, my = float(np.mean(ex)), float(np.mean(ey))
                    if mx < best_x:
                        best_x, ax = mx, a
                    if my < best_y:
                        best_y, ay = my, a
            Xr, rm, rs = self._standardize(X)
            self._mean, self._std = rm, rs
            self._res_wx = _solve_ridge_1d(Xr, resid_target[:, 0], ax)
            self._res_wy = _solve_ridge_1d(Xr, resid_target[:, 1], ay)
            self.selected_alphas = (ax, ay)
            preds = self.predict(X, base_angles=base_in)
            self.cv_rmse_norm = float(np.sqrt(np.mean(np.sum((preds - Y) ** 2, axis=1))))
            return self

        alpha_grid = (0.05, 0.25, 1.0, 4.0)
        ax, ay = 0.25, 0.50
        if len(uniq) >= 4:
            best_x, best_y = float("inf"), float("inf")
            for a in alpha_grid:
                ex, ey = [], []
                for g in uniq:
                    tr, va = grp != g, grp == g
                    X_tr, m, s = self._standardize(X[tr])
                    X_va, _, _ = self._standardize(X[va], m, s)
                    wx = _solve_ridge_1d(X_tr, Y[tr, 0], a)
                    wy = _solve_ridge_1d(X_tr, Y[tr, 1], a)
                    ex.extend(((np.clip(X_va @ wx, 0.0, 1.0) - Y[va, 0]) ** 2).tolist())
                    ey.extend(((np.clip(X_va @ wy, 0.0, 1.0) - Y[va, 1]) ** 2).tolist())
                mx, my = float(np.mean(ex)), float(np.mean(ey))
                if mx < best_x:
                    best_x, ax = mx, a
                if my < best_y:
                    best_y, ay = my, a
        Xd, m, s = self._standardize(X)
        self._mean, self._std = m, s
        self._wx = _solve_ridge_1d(Xd, Y[:, 0], ax)
        self._wy = _solve_ridge_1d(Xd, Y[:, 1], ay)
        self.selected_alphas = (ax, ay)
        preds = self.predict(X)
        self.cv_rmse_norm = float(np.sqrt(np.mean(np.sum((preds - Y) ** 2, axis=1))))
        return self

    def predict(
        self,
        features: np.ndarray,
        *,
        base_angles: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Direct2DScreenEstimator is not fitted")
        X = np.asarray(features, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X[None, :]
        if self.mode == "frozen_encoder_residual":
            base_in = X[:, :2] if base_angles is None else np.asarray(base_angles, dtype=np.float64)
            if base_in.ndim == 1:
                base_in = base_in[None, :]
            Xb, _, _ = self._standardize(base_in, self._base_mean, self._base_std)
            Xr, _, _ = self._standardize(X, self._mean, self._std)
            assert self._wx is not None and self._wy is not None
            assert self._res_wx is not None and self._res_wy is not None
            px = Xb @ self._wx + Xr @ self._res_wx
            py = Xb @ self._wy + Xr @ self._res_wy
        else:
            Xd, _, _ = self._standardize(X, self._mean, self._std)
            assert self._wx is not None and self._wy is not None
            px = Xd @ self._wx
            py = Xd @ self._wy
        out = np.clip(np.column_stack((px, py)), 0.0, 1.0).astype(np.float32)
        return out[0] if single else out

    def adapt_few_shot(
        self,
        features: np.ndarray,
        confirmed_xy: np.ndarray,
        *,
        blend_alpha: float = 0.25,
        prior_reg: float = 4.0,
        base_angles: Optional[np.ndarray] = None,
    ) -> "Direct2DScreenEstimator":
        """WebGazer-inspired regularized few-shot personalization update from verified target labels."""
        if not self.is_fitted:
            raise RuntimeError("Direct2DScreenEstimator must be fitted before adapt_few_shot()")
        X = np.asarray(features, dtype=np.float64)
        Y = np.asarray(confirmed_xy, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
            Y = Y[None, :]
        if len(X) == 0 or len(X) != len(Y):
            return self
        preds = self.predict(X, base_angles=base_angles).astype(np.float64)
        tgts = (1.0 - float(blend_alpha)) * preds + float(blend_alpha) * Y
        if self.mode == "frozen_encoder_residual":
            base_in = X[:, :2] if base_angles is None else np.asarray(base_angles, dtype=np.float64)
            Xb, _, _ = self._standardize(base_in, self._base_mean, self._base_std)
            Xr, _, _ = self._standardize(X, self._mean, self._std)
            assert self._wx is not None and self._wy is not None
            assert self._res_wx is not None and self._res_wy is not None
            res_y = tgts - np.column_stack((Xb @ self._wx, Xb @ self._wy))
            pmat = float(prior_reg) * np.eye(Xr.shape[1], dtype=np.float64)
            self._res_wx = np.linalg.solve(Xr.T @ Xr + pmat, Xr.T @ res_y[:, 0] + float(prior_reg) * self._res_wx)
            self._res_wy = np.linalg.solve(Xr.T @ Xr + pmat, Xr.T @ res_y[:, 1] + float(prior_reg) * self._res_wy)
        else:
            Xd, _, _ = self._standardize(X, self._mean, self._std)
            assert self._wx is not None and self._wy is not None
            pmat = float(prior_reg) * np.eye(Xd.shape[1], dtype=np.float64)
            self._wx = np.linalg.solve(Xd.T @ Xd + pmat, Xd.T @ tgts[:, 0] + float(prior_reg) * self._wx)
            self._wy = np.linalg.solve(Xd.T @ Xd + pmat, Xd.T @ tgts[:, 1] + float(prior_reg) * self._wy)
        return self


def _evaluate_predictions(preds: np.ndarray, gt_xy: np.ndarray) -> Dict[str, Any]:
    diffs = np.asarray(preds, dtype=np.float64) - np.asarray(gt_xy, dtype=np.float64)
    euclid = np.linalg.norm(diffs, axis=1)
    h_range = float(np.max(preds[:, 0]) - np.min(preds[:, 0])) if len(preds) else 0.0
    v_range = float(np.max(preds[:, 1]) - np.min(preds[:, 1])) if len(preds) else 0.0
    return {
        "rmse_norm": round(float(np.sqrt(np.mean(euclid ** 2))), 5),
        "horizontal_rmse_norm": round(float(np.sqrt(np.mean(diffs[:, 0] ** 2))), 5),
        "vertical_rmse_norm": round(float(np.sqrt(np.mean(diffs[:, 1] ** 2))), 5),
        "mean_error_norm": round(float(np.mean(euclid)), 5),
        "horizontal_pred_span": round(h_range, 4),
        "vertical_pred_span": round(v_range, 4),
        "non_degenerate": bool(h_range >= 0.25 and v_range >= 0.20),
        "per_region_error": compute_per_region_error(preds, gt_xy),
    }


def grouped_cv_evaluate_direct_estimator(
    mode: Literal["geometric_only", "neural_angle", "combined_neural_geom", "frozen_encoder_residual"],
    features: np.ndarray,
    screen_xy: np.ndarray,
    *,
    base_angles: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run leak-free leave-one-target-group-out CV evaluation for a Direct2DScreenEstimator."""
    X = np.asarray(features, dtype=np.float64)
    Y = np.asarray(screen_xy, dtype=np.float64)
    grp = _group_ids_from_xy(Y)
    uniq = np.unique(grp)
    if len(uniq) < 4:
        raise ValueError("Need at least 4 distinct screen targets for grouped CV")

    oof_preds = np.zeros_like(Y, dtype=np.float32)
    for g in uniq:
        tr = grp != g
        va = grp == g
        est = Direct2DScreenEstimator(mode=mode)  # type: ignore[arg-type]
        est.fit(
            X[tr],
            Y[tr],
            base_angles=(None if base_angles is None else np.asarray(base_angles)[tr]),
            groups=grp[tr],
        )
        oof_preds[va] = est.predict(
            X[va],
            base_angles=(None if base_angles is None else np.asarray(base_angles)[va]),
        )

    res = _evaluate_predictions(oof_preds, Y)
    res["mode"] = str(mode)
    res["experimental_status"] = Direct2DScreenEstimator.EXPERIMENTAL_TAG
    res["grouped_cv_folds"] = int(len(uniq))
    res["sample_count"] = int(len(Y))
    return res


def compare_direct_screen_estimators(
    *,
    geom_features: np.ndarray,
    neural_angles: np.ndarray,
    screen_xy: np.ndarray,
    encoder_embeddings: Optional[np.ndarray] = None,
    screen_geometry: Optional[ScreenPlaneGeometry] = None,
) -> Dict[str, Any]:
    """Benchmark all P13-E screen mapping formulations via grouped-target CV."""
    geom = np.asarray(geom_features, dtype=np.float64)
    neural = np.asarray(neural_angles, dtype=np.float64)
    xy = np.asarray(screen_xy, dtype=np.float64)
    combined = np.column_stack((neural, geom))

    methods: Dict[str, Any] = {
        "geometric_only": grouped_cv_evaluate_direct_estimator("geometric_only", geom, xy),
        "neural_angle": grouped_cv_evaluate_direct_estimator("neural_angle", neural, xy),
        "combined_neural_geom": grouped_cv_evaluate_direct_estimator("combined_neural_geom", combined, xy),
    }
    if encoder_embeddings is not None and len(encoder_embeddings) == len(xy):
        methods["frozen_encoder_residual"] = grouped_cv_evaluate_direct_estimator(
            "frozen_encoder_residual",
            np.asarray(encoder_embeddings, dtype=np.float64),
            xy,
            base_angles=neural,
        )
    else:
        methods["frozen_encoder_residual"] = {
            "mode": "frozen_encoder_residual",
            "status": "SKIPPED_NO_ENCODER_EMBEDDINGS",
        }

    ray_preds = gaze_ray_screen_intersection_baseline(neural, geometry=screen_geometry)
    ray_eval = _evaluate_predictions(ray_preds, xy)
    ray_eval["mode"] = "ray_screen_intersection_baseline"
    ray_eval["assumptions"] = asdict(screen_geometry or ScreenPlaneGeometry())
    methods["ray_screen_intersection_baseline"] = ray_eval

    ranked = sorted(
        (m for m in methods.values() if "rmse_norm" in m and m["mode"] != "ray_screen_intersection_baseline"),
        key=lambda m: (m["vertical_rmse_norm"], m["rmse_norm"]),
    )
    return {
        "experimental_tag": Direct2DScreenEstimator.EXPERIMENTAL_TAG,
        "methods": methods,
        "best_by_vertical_then_overall_rmse": ranked[0]["mode"] if ranked else "none",
    }


def target_xy_to_discrete_label(
    x_norm: float,
    y_norm: float,
    *,
    mode: Literal["quadrant4", "horizontal2"] = "quadrant4",
    neutral_radius_norm: float = 0.14,
) -> str:
    """Assign canonical target class (`TOP_LEFT`.. or `LEFT`/`RIGHT`) with center `NEUTRAL` dead-zone."""
    dx = float(x_norm) - 0.5
    dy = float(y_norm) - 0.5
    if mode == "horizontal2":
        if abs(dx) < neutral_radius_norm * 0.75:
            return "NEUTRAL"
        return "LEFT" if dx < 0.0 else "RIGHT"
    if math.hypot(dx, dy) < neutral_radius_norm:
        return "NEUTRAL"
    if dy < 0.0:
        return "TOP_LEFT" if dx < 0.0 else "TOP_RIGHT"
    return "BOTTOM_LEFT" if dx < 0.0 else "BOTTOM_RIGHT"


class _TinyTargetMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiscreteTargetClassifier:
    """Experimental discrete screen-target classifier (`ridge_softmax`, `mahalanobis_gaussian`, `guarded_mlp`).

    Explicitly supports a center `NEUTRAL` dead-zone and low-confidence `UNKNOWN` rejection so the
    UI refuses uncertain guesses instead of triggering false selections.
    """

    EXPERIMENTAL_TAG = "EXPERIMENTAL_DISCRETE_TARGET_CLASSIFIER"

    def __init__(
        self,
        *,
        target_mode: Literal["quadrant4", "horizontal2"] = "quadrant4",
        method: Literal["ridge_softmax", "mahalanobis_gaussian", "guarded_mlp"] = "ridge_softmax",
        min_confidence: float = 0.50,
        min_margin: float = 0.08,
        mahalanobis_ood_z2: float = 18.0,
        min_mlp_samples: int = 36,
    ) -> None:
        self.target_mode = str(target_mode)
        self.method = str(method)
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.mahalanobis_ood_z2 = float(mahalanobis_ood_z2)
        self.min_mlp_samples = int(min_mlp_samples)

        self.classes_: Tuple[str, ...] = ()
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._ridge_w: Optional[np.ndarray] = None
        self._maha_means: Optional[np.ndarray] = None
        self._maha_prec: Optional[np.ndarray] = None
        self._mlp: Optional[_TinyTargetMLP] = None
        self.skipped_reason: Optional[str] = None

    def fit(self, features: np.ndarray, labels: Sequence[str]) -> "DiscreteTargetClassifier":
        X = np.asarray(features, dtype=np.float64)
        y_str = [str(lbl) for lbl in labels]
        present = tuple(sorted({lbl for lbl in y_str if lbl != "UNKNOWN"}))
        if len(present) < 2:
            raise ValueError("Need at least 2 distinct target classes to fit DiscreteTargetClassifier")
        self.classes_ = present
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        keep = [i for i, lbl in enumerate(y_str) if lbl in cls_to_idx]
        X = X[keep]
        y_idx = np.array([cls_to_idx[y_str[i]] for i in keep], dtype=np.int64)

        self._mean = np.mean(X, axis=0)
        self._std = np.maximum(np.std(X, axis=0), 1e-6)
        Z = (X - self._mean) / self._std
        K = len(self.classes_)

        if self.method == "ridge_softmax":
            # Include quadratic terms (z**2) so an interior NEUTRAL center class is separable from surrounding corners.
            Xd = np.column_stack((np.ones(len(Z), dtype=np.float64), Z, Z ** 2))
            Y_oh = np.eye(K, dtype=np.float64)[y_idx]
            reg = 1.0 * np.eye(Xd.shape[1], dtype=np.float64)
            reg[0, 0] = 0.0
            self._ridge_w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ Y_oh)
            return self

        if self.method == "mahalanobis_gaussian":
            D = Z.shape[1]
            means = np.zeros((K, D), dtype=np.float64)
            within = np.zeros((D, D), dtype=np.float64)
            for k in range(K):
                zk = Z[y_idx == k]
                means[k] = np.mean(zk, axis=0)
                if len(zk) > 1:
                    diff = zk - means[k]
                    within += diff.T @ diff
            cov = within / max(1, len(Z) - K)
            # Ledoit-style shrinkage toward identity for small-sample stability
            shrink = 0.25 * np.eye(D, dtype=np.float64) + 0.75 * cov
            self._maha_means = means
            self._maha_prec = np.linalg.pinv(shrink)
            return self

        if self.method == "guarded_mlp":
            counts = np.bincount(y_idx, minlength=K)
            if len(Z) < self.min_mlp_samples or int(np.min(counts)) < 3:
                self.skipped_reason = f"SKIPPED_INSUFFICIENT_DATA(n={len(Z)}<{self.min_mlp_samples})"
                self._mlp = None
                return self
            torch.manual_seed(13)
            model = _TinyTargetMLP(Z.shape[1], K)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=2e-2)
            xt = torch.from_numpy(Z.astype(np.float32))
            yt = torch.from_numpy(y_idx)
            model.train()
            for _ in range(120):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(xt), yt)
                loss.backward()
                opt.step()
            model.eval()
            self._mlp = model
            return self

        raise ValueError(f"Unsupported DiscreteTargetClassifier method: {self.method!r}")

    def predict_proba(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(probs [N, K], min_mahalanobis_dist2 [N])`."""
        X = np.asarray(features, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X[None, :]
        assert self._mean is not None and self._std is not None
        Z = (X - self._mean) / self._std
        K = len(self.classes_)
        ood_d2 = np.zeros(len(Z), dtype=np.float64)

        if self.method == "ridge_softmax":
            assert self._ridge_w is not None
            Xd = np.column_stack((np.ones(len(Z), dtype=np.float64), Z, Z ** 2))
            logits = (Xd @ self._ridge_w) * 4.0
        elif self.method == "mahalanobis_gaussian":
            assert self._maha_means is not None and self._maha_prec is not None
            d2 = np.zeros((len(Z), K), dtype=np.float64)
            for k in range(K):
                diff = Z - self._maha_means[k]
                d2[:, k] = np.einsum("ni,ij,nj->n", diff, self._maha_prec, diff)
            ood_d2 = np.min(d2, axis=1)
            logits = -0.5 * d2
        elif self.method == "guarded_mlp":
            if self._mlp is None:
                probs = np.zeros((len(Z), K), dtype=np.float64)
                return (probs[0], float("inf")) if single else (probs, np.full(len(Z), float("inf")))
            with torch.no_grad():
                logits = self._mlp(torch.from_numpy(Z.astype(np.float32))).numpy().astype(np.float64)
        else:
            raise RuntimeError(f"Invalid method {self.method!r}")

        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
        return (probs[0], float(ood_d2[0])) if single else (probs, ood_d2)

    def predict(
        self,
        features: np.ndarray,
        *,
        center_neutral_norm: Optional[np.ndarray] = None,
        neutral_radius_norm: float = 0.14,
    ) -> List[Tuple[str, float, Dict[str, float]]]:
        """Predict `(label, confidence, class_probabilities)` with `NEUTRAL` & `UNKNOWN` gates."""
        probs, ood_d2 = self.predict_proba(features)
        if probs.ndim == 1:
            probs = probs[None, :]
            ood_d2 = np.array([ood_d2], dtype=np.float64)

        out: List[Tuple[str, float, Dict[str, float]]] = []
        for idx in range(len(probs)):
            p = probs[idx]
            prob_map = {cls: round(float(p[c_idx]), 4) for c_idx, cls in enumerate(self.classes_)}
            if self.skipped_reason is not None or float(ood_d2[idx]) > self.mahalanobis_ood_z2:
                out.append(("UNKNOWN", 0.0, prob_map))
                continue
            if center_neutral_norm is not None:
                xy = np.asarray(center_neutral_norm[idx], dtype=np.float64)
                if float(np.hypot(xy[0] - 0.5, xy[1] - 0.5)) < neutral_radius_norm:
                    out.append(("NEUTRAL", 1.0, prob_map))
                    continue
            order = np.argsort(p)[::-1]
            top_idx = int(order[0])
            top_p = float(p[top_idx])
            second_p = float(p[int(order[1])]) if len(order) > 1 else 0.0
            if top_p < self.min_confidence or (top_p - second_p) < self.min_margin:
                out.append(("UNKNOWN", round(top_p, 4), prob_map))
            else:
                out.append((self.classes_[top_idx], round(top_p, 4), prob_map))
        return out


def apply_experimental_target_assist(
    raw_cursor_xy: Tuple[float, float],
    discrete_label: str,
    confidence: float,
    *,
    layout_mode: str = "focus4",
    min_assist_confidence: float = 0.65,
) -> Dict[str, Any]:
    """Optionally suggest highlighted UI slot without altering or falsifying raw gaze cursor coordinates."""
    suggested_slot: Optional[str] = None
    if confidence >= min_assist_confidence and discrete_label not in ("UNKNOWN", "NEUTRAL"):
        if layout_mode == "focus4" and discrete_label in QUADRANT4_CLASSES:
            suggested_slot = discrete_label
        elif layout_mode == "horizontal2" and discrete_label in HORIZONTAL2_CLASSES:
            suggested_slot = discrete_label
    return {
        "raw_cursor_xy": (round(float(raw_cursor_xy[0]), 4), round(float(raw_cursor_xy[1]), 4)),
        "discrete_target_label": str(discrete_label),
        "discrete_confidence": round(float(confidence), 4),
        "suggested_target_slot": suggested_slot,
        "experimental_assist_active": bool(suggested_slot is not None),
    }


def evaluate_discrete_target_classifiers(
    fit_features: np.ndarray,
    fit_xy: np.ndarray,
    val_features: np.ndarray,
    val_xy: np.ndarray,
    *,
    target_mode: Literal["quadrant4", "horizontal2"] = "quadrant4",
    min_mlp_samples: int = 36,
) -> Dict[str, Any]:
    """Compare Ridge-softmax, Mahalanobis Gaussian, and Guarded MLP on independent targets."""
    fit_labels = [target_xy_to_discrete_label(float(x), float(y), mode=target_mode) for x, y in fit_xy]
    val_labels = [target_xy_to_discrete_label(float(x), float(y), mode=target_mode) for x, y in val_xy]

    methods = ("ridge_softmax", "mahalanobis_gaussian", "guarded_mlp")
    results: Dict[str, Any] = {}
    for meth in methods:
        clf = DiscreteTargetClassifier(
            target_mode=target_mode,
            method=meth,  # type: ignore[arg-type]
            min_mlp_samples=min_mlp_samples,
        ).fit(fit_features, fit_labels)
        if clf.skipped_reason is not None:
            results[meth] = {
                "method": meth,
                "status": clf.skipped_reason,
                "experimental_tag": DiscreteTargetClassifier.EXPERIMENTAL_TAG,
            }
            continue
        preds = clf.predict(val_features)
        pred_lbls = [p[0] for p in preds]
        non_unknown = [i for i, pl in enumerate(pred_lbls) if pl != "UNKNOWN"]
        correct_all = sum(1 for pl, gt in zip(pred_lbls, val_labels) if pl == gt)
        false_activations = sum(
            1 for pl, gt in zip(pred_lbls, val_labels) if pl not in ("UNKNOWN", "NEUTRAL") and pl != gt
        )
        n = max(1, len(val_labels))
        results[meth] = {
            "method": meth,
            "target_mode": target_mode,
            "experimental_tag": DiscreteTargetClassifier.EXPERIMENTAL_TAG,
            "accuracy_all": round(correct_all / n, 4),
            "accuracy_accepted": round(
                sum(1 for i in non_unknown if pred_lbls[i] == val_labels[i]) / max(1, len(non_unknown)),
                4,
            ),
            "unknown_reject_rate": round((n - len(non_unknown)) / n, 4),
            "false_activation_rate": round(false_activations / n, 4),
            "sample_count_fit": int(len(fit_labels)),
            "sample_count_val": int(len(val_labels)),
        }
    return {
        "experimental_tag": DiscreteTargetClassifier.EXPERIMENTAL_TAG,
        "target_mode": target_mode,
        "methods": results,
    }


@dataclass(frozen=True)
class TargetSelectionStep:
    """Output of one fixation-aware target selection step with explicit abstention."""

    candidate_slot: Optional[str]
    confirmed_slot: Optional[str]
    confidence: float
    abstained: bool
    status_reason: str


class TargetSelectionPipeline:
    """Combines continuous cursor, discrete confidence/OOD gate, hysteresis & fixation duration."""

    def __init__(
        self,
        *,
        layout_mode: str = "focus4",
        dwell_seconds: float = 1.2,
        min_confidence: float = 0.65,
        hysteresis_margin_norm: float = 0.03,
        neutral_radius_norm: float = 0.12,
    ) -> None:
        self.layout_mode = str(layout_mode)
        self.dwell_seconds = max(0.3, float(dwell_seconds))
        self.min_confidence = float(min_confidence)
        self.hysteresis_margin_norm = float(hysteresis_margin_norm)
        self.neutral_radius_norm = float(neutral_radius_norm)
        self._active_slot: Optional[str] = None
        self._dwell_s: float = 0.0

    def reset(self) -> None:
        self._active_slot = None
        self._dwell_s = 0.0

    def _slot_from_xy(self, x: float, y: float, *, current_slot: Optional[str]) -> Optional[str]:
        if math.hypot(x - 0.5, y - 0.5) < self.neutral_radius_norm:
            return "NEUTRAL"
        margin = self.hysteresis_margin_norm
        if self.layout_mode == "horizontal2":
            if current_slot == "LEFT" and x < (0.5 + margin):
                return "LEFT"
            if current_slot == "RIGHT" and x >= (0.5 - margin):
                return "RIGHT"
            return "LEFT" if x < 0.48 else ("RIGHT" if x > 0.52 else "NEUTRAL")
        # focus4
        in_x_band = abs(x - 0.5) < 0.02
        in_y_band = abs(y - 0.5) < 0.02
        if current_slot in QUADRANT4_CLASSES:
            l_side = current_slot.endswith("LEFT")
            t_side = current_slot.startswith("TOP")
            x_ok = (x < 0.5 + margin) if l_side else (x >= 0.5 - margin)
            y_ok = (y < 0.5 + margin) if t_side else (y >= 0.5 - margin)
            if x_ok and y_ok:
                return current_slot
        if in_x_band and in_y_band:
            return "NEUTRAL"
        return target_xy_to_discrete_label(x, y, mode="quadrant4")

    def step(
        self,
        raw_cursor_xy: Optional[Tuple[float, float]],
        *,
        discrete_label: Optional[str] = None,
        confidence: float = 1.0,
        calibration_validated: bool = True,
        dt_s: float = 0.05,
    ) -> TargetSelectionStep:
        if not calibration_validated:
            self.reset()
            return TargetSelectionStep(None, None, 0.0, True, "unvalidated_calibration_abstain")
        if raw_cursor_xy is None or float(confidence) < self.min_confidence or discrete_label == "UNKNOWN":
            self.reset()
            return TargetSelectionStep(None, None, round(float(confidence), 4), True, "low_confidence_or_unknown_abstain")

        slot = (
            discrete_label
            if discrete_label in (QUADRANT4_CLASSES + HORIZONTAL2_CLASSES + ("NEUTRAL",))
            else self._slot_from_xy(raw_cursor_xy[0], raw_cursor_xy[1], current_slot=self._active_slot)
        )
        if slot in (None, "NEUTRAL"):
            self.reset()
            return TargetSelectionStep("NEUTRAL", None, round(float(confidence), 4), True, "neutral_zone_abstain")

        if slot != self._active_slot:
            self._active_slot = slot
            self._dwell_s = 0.0
            return TargetSelectionStep(slot, None, round(float(confidence), 4), False, "candidate_fixation_started")

        self._dwell_s += max(0.0, float(dt_s))
        if (self._dwell_s + 1e-6) >= self.dwell_seconds:
            self._dwell_s = 0.0
            return TargetSelectionStep(slot, slot, round(float(confidence), 4), False, "selection_confirmed")
        return TargetSelectionStep(slot, None, round(float(confidence), 4), False, "fixation_dwelling")


def evaluate_target_selection_metrics(trials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute accepted accuracy, abstention rate, wrong-target rate, completion time & accidental requests."""
    total = max(1, len(trials))
    accepted_trials = [t for t in trials if t.get("confirmed_slot") not in (None, "NEUTRAL", "UNKNOWN")]
    correct_accepted = [t for t in accepted_trials if t.get("confirmed_slot") == t.get("true_slot")]
    wrong_accepted = [
        t for t in accepted_trials if t.get("true_slot") not in (None, "NEUTRAL") and t.get("confirmed_slot") != t.get("true_slot")
    ]
    accidental = [
        t for t in accepted_trials if t.get("true_slot") in (None, "NEUTRAL")
    ]
    abstained = [t for t in trials if t.get("confirmed_slot") in (None, "NEUTRAL", "UNKNOWN")]
    comp_times = [float(t["completion_s"]) for t in correct_accepted if t.get("completion_s") is not None]
    return {
        "total_trials": len(trials),
        "accepted_count": len(accepted_trials),
        "accepted_accuracy": round(len(correct_accepted) / max(1, len(accepted_trials)), 4),
        "abstention_rate": round(len(abstained) / float(total), 4),
        "wrong_target_selection_rate": round(len(wrong_accepted) / float(total), 4),
        "mean_task_completion_s": round(float(np.mean(comp_times)), 3) if comp_times else None,
        "accidental_request_rate": round(len(accidental) / float(total), 4),
    }
