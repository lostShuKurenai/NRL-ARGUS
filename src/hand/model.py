"""PyTorch MLP gesture classifier and versioned checkpoint serialization."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.hand.dataset import TRAINABLE_GESTURE_CLASSES
from src.hand.geometry_features import FEATURE_DIMS_BY_SCHEMA, SCHEMA_V1_63D

DEFAULT_SELECTED_CHECKPOINT_PATH = Path("models/hand/hand_mlp_selected.pt")
DEFAULT_V2_SELECTED_CHECKPOINT_PATH = Path("models/hand_v2/hand_mlp_v2_selected.pt")


@dataclass(frozen=True)
class HandModelConfig:
    """Architecture hyperparameters for the candidate MLP gesture classifier."""

    input_dim: int = 63
    hidden_dims: Tuple[int, int] = (128, 64)
    num_classes: int = len(TRAINABLE_GESTURE_CLASSES)
    dropout: float = 0.2
    use_layernorm: bool = False


class HandGestureMLP(nn.Module):
    """Compact CPU-friendly MLP with optional LayerNorm and Dropout regularization."""

    def __init__(self, config: Optional[HandModelConfig] = None) -> None:
        super().__init__()
        self.config = config or HandModelConfig()
        h1, h2 = self.config.hidden_dims
        if not self.config.use_layernorm:
            # Keep exact layer indices (0, 3, 5) for v1 checkpoint state_dict compatibility.
            self.network = nn.Sequential(
                nn.Linear(self.config.input_dim, h1),
                nn.ReLU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(h1, h2),
                nn.ReLU(),
                nn.Linear(h2, self.config.num_classes),
            )
        else:
            self.network = nn.Sequential(
                nn.Linear(self.config.input_dim, h1),
                nn.LayerNorm(h1),
                nn.ReLU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(h1, h2),
                nn.LayerNorm(h2),
                nn.ReLU(),
                nn.Dropout(self.config.dropout * 0.5),
                nn.Linear(h2, self.config.num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def save_hand_checkpoint(
    path: Path,
    *,
    model: HandGestureMLP,
    feature_schema_version: str,
    class_names: Sequence[str] = TRAINABLE_GESTURE_CLASSES,
    validation_metrics: Optional[Dict[str, Any]] = None,
    min_confidence: float = 0.75,
    min_margin: float = 0.15,
    image_width: int = 640,
    image_height: int = 480,
    feature_mean: Optional[Sequence[float]] = None,
    feature_std: Optional[Sequence[float]] = None,
    model_variant: str = "mlp_v1",
) -> Path:
    """Persist model weights and explicit schema/safety metadata (primitives only)."""
    if feature_schema_version not in FEATURE_DIMS_BY_SCHEMA:
        raise ValueError(f"Unknown feature schema version: {feature_schema_version!r}")
    expected_dim = FEATURE_DIMS_BY_SCHEMA[feature_schema_version]
    if model.config.input_dim != expected_dim:
        raise ValueError(
            f"Model input_dim={model.config.input_dim} does not match "
            f"{feature_schema_version} ({expected_dim})"
        )

    mean_list = None
    std_list = None
    if feature_mean is not None or feature_std is not None:
        if feature_mean is None or feature_std is None:
            raise ValueError("feature_mean and feature_std must both be provided together")
        mean_arr = np.asarray(feature_mean, dtype=np.float32)
        std_arr = np.asarray(feature_std, dtype=np.float32)
        if mean_arr.shape != (expected_dim,) or std_arr.shape != (expected_dim,):
            raise ValueError("Standardization vector shape mismatch")
        if not (np.all(np.isfinite(mean_arr)) and np.all(np.isfinite(std_arr)) and np.all(std_arr > 0)):
            raise ValueError("Standardization stats must be finite with positive std")
        mean_list = [float(v) for v in mean_arr]
        std_list = [float(v) for v in std_arr]

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": "nrl_argus_hand_ckpt_v2" if mean_list is not None or model.config.use_layernorm else "nrl_argus_hand_ckpt_v1",
        "model_variant": str(model_variant),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state_dict": model.state_dict(),
        "model_config": {
            "input_dim": int(model.config.input_dim),
            "hidden_dims": [int(model.config.hidden_dims[0]), int(model.config.hidden_dims[1])],
            "num_classes": int(model.config.num_classes),
            "dropout": float(model.config.dropout),
            "use_layernorm": bool(model.config.use_layernorm),
        },
        "feature_schema_version": str(feature_schema_version),
        "class_names": [str(c) for c in class_names],
        "camera_mirrored": False,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "feature_standardization": {
            "enabled": mean_list is not None,
            "mean": mean_list,
            "std": std_list,
        },
        "rejection_thresholds": {
            "min_confidence": float(min_confidence),
            "min_margin": float(min_margin),
        },
        "validation_metrics": validation_metrics or {},
    }
    torch.save(payload, out_path)
    return out_path


def apply_checkpoint_standardization(features: np.ndarray, payload: Dict[str, Any]) -> np.ndarray:
    """Apply training-fitted feature standardization if enabled in checkpoint payload."""
    std_meta = payload.get("feature_standardization") or {}
    if not std_meta.get("enabled"):
        return np.asarray(features, dtype=np.float32)
    mean = np.asarray(std_meta["mean"], dtype=np.float32)
    std = np.asarray(std_meta["std"], dtype=np.float32)
    return ((np.asarray(features, dtype=np.float32) - mean) / std).astype(np.float32)


def load_hand_checkpoint(
    path: Path,
    *,
    expected_schema_version: Optional[str] = None,
) -> Tuple[HandGestureMLP, Dict[str, Any]]:
    """Load and validate a hand gesture checkpoint on CPU with weights_only=True."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Hand classifier checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "model_config" not in payload:
        raise ValueError(f"Invalid checkpoint payload in {ckpt_path}")

    schema = str(payload.get("feature_schema_version", ""))
    if schema not in FEATURE_DIMS_BY_SCHEMA:
        raise ValueError(f"Unsupported checkpoint feature schema: {schema!r}")
    if expected_schema_version is not None and schema != expected_schema_version:
        raise ValueError(
            f"Checkpoint schema mismatch: expected {expected_schema_version!r}, got {schema!r}"
        )

    if bool(payload.get("camera_mirrored", True)):
        raise ValueError("Checkpoint camera_mirrored must be False for NRL_ARGUS")

    mc = payload["model_config"]
    input_dim = int(mc["input_dim"])
    if input_dim != FEATURE_DIMS_BY_SCHEMA[schema]:
        raise ValueError(
            f"Checkpoint input_dim={input_dim} inconsistent with schema {schema}"
        )

    class_names = list(payload.get("class_names", []))
    num_classes = int(mc["num_classes"])
    if len(class_names) != num_classes:
        raise ValueError(
            f"Checkpoint class_names length ({len(class_names)}) != num_classes ({num_classes})"
        )

    hidden = tuple(int(v) for v in mc["hidden_dims"])
    if len(hidden) != 2:
        raise ValueError(f"Expected 2 hidden_dims, got {hidden}")

    cfg = HandModelConfig(
        input_dim=input_dim,
        hidden_dims=(hidden[0], hidden[1]),
        num_classes=num_classes,
        dropout=float(mc["dropout"]),
        use_layernorm=bool(mc.get("use_layernorm", False)),
    )
    model = HandGestureMLP(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
