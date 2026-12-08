"""PyTorch training, early stopping, evaluation, and schema comparison pipeline."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.hand.dataset import TRAINABLE_GESTURE_CLASSES
from src.hand.geometry_features import (
    FEATURE_DIMS_BY_SCHEMA,
    SCHEMA_V1_63D,
    SCHEMA_V2_GEOM_84D,
    SCHEMA_V2_GEOM_HANDEDNESS_86D,
    SCHEMA_V3_FLEX_GEOM_104D,
)
from src.hand.model import (
    DEFAULT_SELECTED_CHECKPOINT_PATH,
    DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
    HandGestureMLP,
    HandModelConfig,
    apply_checkpoint_standardization,
    load_hand_checkpoint,
    save_hand_checkpoint,
)

MOVEMENT_CLASS_NAMES = frozenset({"point_up", "point_left", "point_right", "point_down"})
NON_MOVEMENT_CLASS_NAMES = frozenset({"open_palm", "closed_fist", "other_hand"})


def set_reproducible_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and CPU PyTorch seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters for hand gesture classification."""

    seed: int = 42
    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12
    hidden_dims: Tuple[int, int] = (128, 64)
    dropout: float = 0.2
    use_layernorm: bool = False
    standardize_features: bool = False
    label_smoothing: float = 0.0
    lr_scheduler: str = "none"
    model_variant: str = "mlp_v1"
    min_confidence: float = 0.75
    min_margin: float = 0.15


def fit_feature_standardizer(X_train: np.ndarray, min_std: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and clamped std strictly from training samples."""
    arr = np.asarray(X_train, dtype=np.float32)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError("X_train must be a non-empty 2D array")
    mean = np.mean(arr, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(arr, axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, min_std).astype(np.float32)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply pre-fitted mean/std feature standardization."""
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)


def compute_false_movement_intent_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: Sequence[str] = TRAINABLE_GESTURE_CLASSES,
    *,
    min_confidence: float = 0.75,
    min_margin: float = 0.15,
) -> Dict[str, Any]:
    """Measure raw and confidence/margin-gated false movement-intent rates on non-movement poses."""
    total = len(y_true)
    if total == 0:
        return {
            "non_movement_support": 0,
            "raw_false_movement_count": 0,
            "raw_false_movement_rate": 0.0,
            "gated_false_movement_count": 0,
            "gated_false_movement_rate": 0.0,
            "accepted_coverage": 0.0,
            "accepted_accuracy": 0.0,
            "breakdown_by_true_class": {},
        }

    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    top1_prob = sorted_probs[:, 0]
    top2_prob = sorted_probs[:, 1] if probs.shape[1] > 1 else np.zeros(total, dtype=np.float32)
    margins = top1_prob - top2_prob
    preds = np.argmax(probs, axis=1)
    accepted = (top1_prob >= min_confidence) & (margins >= min_margin)

    non_move_total = 0
    raw_false = 0
    gated_false = 0
    breakdown: Dict[str, Dict[str, int]] = {}
    for cls_name in class_names:
        if cls_name in NON_MOVEMENT_CLASS_NAMES:
            breakdown[str(cls_name)] = {"support": 0, "raw_false_move": 0, "gated_false_move": 0}

    for i in range(total):
        t_name = str(class_names[int(y_true[i])])
        p_name = str(class_names[int(preds[i])])
        if t_name in NON_MOVEMENT_CLASS_NAMES:
            non_move_total += 1
            breakdown[t_name]["support"] += 1
            if p_name in MOVEMENT_CLASS_NAMES:
                raw_false += 1
                breakdown[t_name]["raw_false_move"] += 1
                if accepted[i]:
                    gated_false += 1
                    breakdown[t_name]["gated_false_move"] += 1

    acc_count = int(np.sum(accepted))
    acc_correct = int(np.sum((preds == y_true) & accepted))
    return {
        "non_movement_support": non_move_total,
        "raw_false_movement_count": raw_false,
        "raw_false_movement_rate": round(raw_false / non_move_total, 4) if non_move_total > 0 else 0.0,
        "gated_false_movement_count": gated_false,
        "gated_false_movement_rate": round(gated_false / non_move_total, 4) if non_move_total > 0 else 0.0,
        "accepted_coverage": round(acc_count / total, 4),
        "accepted_accuracy": round(acc_correct / acc_count, 4) if acc_count > 0 else 0.0,
        "breakdown_by_true_class": breakdown,
    }


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute an integer confusion matrix [true, pred] without sklearn."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = TRAINABLE_GESTURE_CLASSES,
) -> Dict[str, Any]:
    """Compute per-class precision/recall/F1, macro F1, accuracy, and confusion matrix."""
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    per_class: Dict[str, Dict[str, Any]] = {}
    f1_scores: List[float] = []

    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[str(name)] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
    macro_f1 = float(sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def measure_cpu_inference_latency_ms(
    model: HandGestureMLP,
    X: np.ndarray,
    *,
    max_samples: int = 200,
) -> Dict[str, float]:
    """Measure single-sample CPU forward-pass latency in milliseconds."""
    if len(X) == 0:
        return {"avg_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    model.eval()
    n = min(len(X), max_samples)
    latencies: List[float] = []
    with torch.no_grad():
        for i in range(n):
            sample = torch.tensor(X[i : i + 1], dtype=torch.float32)
            t0 = time.perf_counter()
            _ = model(sample)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(latencies)
    p95_idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return {
        "avg_ms": round(statistics.mean(ordered), 4),
        "median_ms": round(statistics.median(ordered), 4),
        "p95_ms": round(ordered[p95_idx], 4),
    }


def _eval_split(
    model: HandGestureMLP,
    X: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
    class_names: Sequence[str],
    *,
    min_confidence: float = 0.75,
    min_margin: float = 0.15,
) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    inputs = torch.tensor(X, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.long)
    with torch.no_grad():
        logits = model(inputs)
        loss = float(criterion(logits, targets).item())
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
    metrics = compute_classification_metrics(y, preds, class_names)
    metrics["false_movement_intent"] = compute_false_movement_intent_metrics(
        probs,
        y,
        class_names,
        min_confidence=min_confidence,
        min_margin=min_margin,
    )
    return loss, metrics


def train_hand_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    schema_version: str,
    checkpoint_path: Path,
    class_names: Sequence[str] = TRAINABLE_GESTURE_CLASSES,
    config: Optional[TrainingConfig] = None,
) -> Dict[str, Any]:
    """Train HandGestureMLP with early stopping and save best-validation checkpoint."""
    cfg = config or TrainingConfig()
    set_reproducible_seed(cfg.seed)

    if schema_version not in FEATURE_DIMS_BY_SCHEMA:
        raise ValueError(f"Unsupported schema_version: {schema_version!r}")
    expected_dim = FEATURE_DIMS_BY_SCHEMA[schema_version]
    if X_train.ndim != 2 or X_train.shape[1] != expected_dim or X_val.shape[1] != expected_dim:
        raise ValueError(
            f"Feature shape mismatch for {schema_version}: "
            f"train={X_train.shape}, val={X_val.shape}"
        )
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Both X_train and X_val must be non-empty")

    feat_mean: Optional[np.ndarray] = None
    feat_std: Optional[np.ndarray] = None
    X_train_use = np.asarray(X_train, dtype=np.float32)
    X_val_use = np.asarray(X_val, dtype=np.float32)
    if cfg.standardize_features:
        feat_mean, feat_std = fit_feature_standardizer(X_train_use)
        X_train_use = apply_standardizer(X_train_use, feat_mean, feat_std)
        X_val_use = apply_standardizer(X_val_use, feat_mean, feat_std)

    model = HandGestureMLP(
        HandModelConfig(
            input_dim=expected_dim,
            hidden_dims=cfg.hidden_dims,
            num_classes=len(class_names),
            dropout=cfg.dropout,
            use_layernorm=cfg.use_layernorm,
        )
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        if cfg.lr_scheduler == "cosine"
        else None
    )

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_use, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=min(cfg.batch_size, len(X_train_use)),
        shuffle=True,
        generator=gen,
    )

    best_val_loss = float("inf")
    best_macro_f1 = -1.0
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    epochs_without_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / len(X_train_use)
        val_loss, val_metrics = _eval_split(
            model,
            X_val_use,
            y_val,
            criterion,
            class_names,
            min_confidence=cfg.min_confidence,
            min_margin=cfg.min_margin,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )

        improved = (val_metrics["macro_f1"] > best_macro_f1 + 1e-4) or (
            abs(val_metrics["macro_f1"] - best_macro_f1) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_macro_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improve = 0
            save_hand_checkpoint(
                checkpoint_path,
                model=model,
                feature_schema_version=schema_version,
                class_names=class_names,
                validation_metrics={
                    **val_metrics,
                    "val_loss": round(val_loss, 5),
                    "best_epoch": epoch,
                },
                min_confidence=cfg.min_confidence,
                min_margin=cfg.min_margin,
                feature_mean=feat_mean,
                feature_std=feat_std,
                model_variant=cfg.model_variant,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= cfg.patience:
                break

    best_model, _ = load_hand_checkpoint(checkpoint_path, expected_schema_version=schema_version)
    cpu_latency = measure_cpu_inference_latency_ms(best_model, X_val_use)
    return {
        "schema_version": schema_version,
        "model_variant": cfg.model_variant,
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_loss": round(best_val_loss, 5),
        "validation_metrics": best_metrics,
        "cpu_inference_latency_ms": cpu_latency,
        "history": history,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a saved checkpoint on a dataset split (val or untouched test)."""
    model, payload = load_hand_checkpoint(checkpoint_path)
    class_names = payload["class_names"]
    thresholds = payload.get("rejection_thresholds", {})
    min_conf = float(thresholds.get("min_confidence", 0.75))
    min_margin = float(thresholds.get("min_margin", 0.15))
    X_eval = apply_checkpoint_standardization(X, payload)
    criterion = nn.CrossEntropyLoss()
    loss, metrics = _eval_split(
        model,
        X_eval,
        y,
        criterion,
        class_names,
        min_confidence=min_conf,
        min_margin=min_margin,
    )
    cpu_latency = measure_cpu_inference_latency_ms(model, X_eval)
    return {
        "checkpoint_path": str(checkpoint_path),
        "model_variant": payload.get("model_variant", "mlp_v1"),
        "feature_schema_version": payload["feature_schema_version"],
        "standardized": bool((payload.get("feature_standardization") or {}).get("enabled", False)),
        "loss": round(loss, 5),
        "metrics": metrics,
        "cpu_inference_latency_ms": cpu_latency,
    }


def compare_feature_schemas(
    processed_dir: Path,
    models_out_dir: Path,
    *,
    schemas: Sequence[str] = (
        SCHEMA_V1_63D,
        SCHEMA_V2_GEOM_84D,
        SCHEMA_V2_GEOM_HANDEDNESS_86D,
    ),
    config: Optional[TrainingConfig] = None,
) -> Dict[str, Any]:
    """Train and compare 63D, 84D, and 86D models on the validation split only."""
    results: Dict[str, Any] = {}
    best_schema = None
    best_f1 = -1.0

    for schema in schemas:
        npz_path = Path(processed_dir) / f"dataset_{schema}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Prepared dataset missing: {npz_path}")
        data = np.load(npz_path, allow_pickle=False)
        class_names = [str(c) for c in data["class_names"]]
        ckpt_path = Path(models_out_dir) / f"hand_mlp_{schema}.pt"
        summary = train_hand_classifier(
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            schema_version=schema,
            checkpoint_path=ckpt_path,
            class_names=class_names,
            config=config,
        )
        results[schema] = summary
        val_f1 = summary["validation_metrics"]["macro_f1"]
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_schema = schema

    canonical_ckpt: Optional[Path] = None
    if best_schema is not None:
        selected_src = Path(results[best_schema]["checkpoint_path"])
        canonical_ckpt = Path(models_out_dir) / DEFAULT_SELECTED_CHECKPOINT_PATH.name
        shutil.copy2(selected_src, canonical_ckpt)

    comparison = {
        "selection_basis": "validation_split_only (test_split_untouched)",
        "selected_schema": best_schema,
        "selected_checkpoint": str(canonical_ckpt) if canonical_ckpt else None,
        "schema_specific_selected_checkpoint": (
            results[best_schema]["checkpoint_path"] if best_schema else None
        ),
        "results_by_schema": results,
    }
    report_path = Path(models_out_dir) / "schema_comparison_val.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return comparison


def default_v2_candidates() -> List[Tuple[str, str, TrainingConfig]]:
    """Return regularized V2 candidate architectures and feature schemas."""
    return [
        (
            "v2_84d_std_mlp128_64",
            SCHEMA_V2_GEOM_84D,
            TrainingConfig(
                seed=42,
                batch_size=32,
                epochs=90,
                lr=1e-3,
                weight_decay=5e-4,
                patience=16,
                hidden_dims=(128, 64),
                dropout=0.25,
                use_layernorm=False,
                standardize_features=True,
                label_smoothing=0.03,
                lr_scheduler="cosine",
                model_variant="v2_84d_std_mlp128_64",
            ),
        ),
        (
            "v3_104d_std_mlp128_64",
            SCHEMA_V3_FLEX_GEOM_104D,
            TrainingConfig(
                seed=42,
                batch_size=32,
                epochs=90,
                lr=1e-3,
                weight_decay=1e-3,
                patience=16,
                hidden_dims=(128, 64),
                dropout=0.30,
                use_layernorm=False,
                standardize_features=True,
                label_smoothing=0.05,
                lr_scheduler="cosine",
                model_variant="v3_104d_std_mlp128_64",
            ),
        ),
        (
            "v3_104d_std_ln_mlp192_96",
            SCHEMA_V3_FLEX_GEOM_104D,
            TrainingConfig(
                seed=42,
                batch_size=32,
                epochs=90,
                lr=1e-3,
                weight_decay=1e-3,
                patience=16,
                hidden_dims=(192, 96),
                dropout=0.30,
                use_layernorm=True,
                standardize_features=True,
                label_smoothing=0.05,
                lr_scheduler="cosine",
                model_variant="v3_104d_std_ln_mlp192_96",
            ),
        ),
        (
            "v3_104d_std_mlp96_48",
            SCHEMA_V3_FLEX_GEOM_104D,
            TrainingConfig(
                seed=42,
                batch_size=32,
                epochs=90,
                lr=1e-3,
                weight_decay=1e-3,
                patience=16,
                hidden_dims=(96, 48),
                dropout=0.25,
                use_layernorm=False,
                standardize_features=True,
                label_smoothing=0.05,
                lr_scheduler="cosine",
                model_variant="v3_104d_std_mlp96_48",
            ),
        ),
    ]


def compare_v2_candidates_with_session_cv(
    processed_dir: Path,
    models_out_dir: Path,
    *,
    candidates: Optional[Sequence[Tuple[str, str, TrainingConfig]]] = None,
) -> Dict[str, Any]:
    """Compare regularized V2 candidates using session-separated LOSO CV on train+val only.

    Strictly reserves `test` split untouched during candidate comparison and selection.
    """
    import tempfile

    cand_list = list(candidates) if candidates is not None else default_v2_candidates()
    models_dir = Path(models_out_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    loaded_by_schema: Dict[str, Any] = {}
    for _, schema, _ in cand_list:
        if schema not in loaded_by_schema:
            npz_path = Path(processed_dir) / f"dataset_{schema}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Prepared V2 dataset missing: {npz_path}")
            loaded_by_schema[schema] = np.load(npz_path, allow_pickle=False)

    results: Dict[str, Any] = {}
    best_name: Optional[str] = None
    best_score: Tuple[float, float, float] = (-1.0, -1.0, -1.0)

    for cand_name, schema, cfg in cand_list:
        data = loaded_by_schema[schema]
        class_names = [str(c) for c in data["class_names"]]
        X_dev = np.concatenate([data["X_train"], data["X_val"]], axis=0)
        y_dev = np.concatenate([data["y_train"], data["y_val"]], axis=0)
        s_dev = np.concatenate([data["sessions_train"], data["sessions_val"]], axis=0)
        dev_sessions = sorted({str(s) for s in s_dev})

        fold_metrics: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for val_sess in dev_sessions:
                val_mask = s_dev == val_sess
                tr_mask = ~val_mask
                fold_ckpt = Path(tmpdir) / f"{cand_name}_{val_sess}.pt"
                fold_res = train_hand_classifier(
                    X_dev[tr_mask],
                    y_dev[tr_mask],
                    X_dev[val_mask],
                    y_dev[val_mask],
                    schema_version=schema,
                    checkpoint_path=fold_ckpt,
                    class_names=class_names,
                    config=cfg,
                )
                vm = fold_res["validation_metrics"]
                fmi = vm["false_movement_intent"]
                fold_metrics.append(
                    {
                        "val_session": val_sess,
                        "accuracy": vm["accuracy"],
                        "macro_f1": vm["macro_f1"],
                        "closed_fist_recall": vm["per_class"]["closed_fist"]["recall"],
                        "open_palm_f1": vm["per_class"]["open_palm"]["f1"],
                        "other_hand_recall": vm["per_class"]["other_hand"]["recall"],
                        "raw_false_movement_rate": fmi["raw_false_movement_rate"],
                        "gated_false_movement_rate": fmi["gated_false_movement_rate"],
                        "accepted_coverage": fmi["accepted_coverage"],
                    }
                )

        mean_acc = round(statistics.mean(m["accuracy"] for m in fold_metrics), 4)
        mean_f1 = round(statistics.mean(m["macro_f1"] for m in fold_metrics), 4)
        mean_gated_fmr = round(statistics.mean(m["gated_false_movement_rate"] for m in fold_metrics), 4)
        mean_raw_fmr = round(statistics.mean(m["raw_false_movement_rate"] for m in fold_metrics), 4)
        mean_fist_rec = round(statistics.mean(m["closed_fist_recall"] for m in fold_metrics), 4)
        mean_other_rec = round(statistics.mean(m["other_hand_recall"] for m in fold_metrics), 4)

        # Train candidate on train_sessions -> early-stop on val_sessions (test still untouched)
        cand_ckpt = models_dir / f"hand_mlp_{cand_name}.pt"
        train_summary = train_hand_classifier(
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            schema_version=schema,
            checkpoint_path=cand_ckpt,
            class_names=class_names,
            config=cfg,
        )

        results[cand_name] = {
            "candidate_name": cand_name,
            "schema_version": schema,
            "checkpoint_path": str(cand_ckpt),
            "dev_loso_sessions": dev_sessions,
            "dev_loso_summary": {
                "mean_accuracy": mean_acc,
                "mean_macro_f1": mean_f1,
                "mean_closed_fist_recall": mean_fist_rec,
                "mean_other_hand_recall": mean_other_rec,
                "mean_raw_false_movement_rate": mean_raw_fmr,
                "mean_gated_false_movement_rate": mean_gated_fmr,
            },
            "dev_loso_folds": fold_metrics,
            "val_split_summary": {
                k: v for k, v in train_summary.items() if k != "history"
            },
        }

        score = (mean_f1, -mean_gated_fmr, mean_acc)
        if score > best_score:
            best_score = score
            best_name = cand_name

    selected_ckpt: Optional[Path] = None
    if best_name is not None:
        src = Path(results[best_name]["checkpoint_path"])
        selected_ckpt = models_dir / DEFAULT_V2_SELECTED_CHECKPOINT_PATH.name
        shutil.copy2(src, selected_ckpt)

    comparison = {
        "selection_basis": "dev_loso_cv_and_val_only (reserved_test_session_untouched)",
        "selected_candidate": best_name,
        "selected_schema": results[best_name]["schema_version"] if best_name else None,
        "selected_checkpoint": str(selected_ckpt) if selected_ckpt else None,
        "results_by_candidate": results,
    }
    report_path = models_dir / "candidate_comparison_val.json"
    report_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return comparison
