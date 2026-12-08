"""ARGUS-GazeNet: Lightweight dual-eye + facial geometry PyTorch gaze estimation models."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EYE_CROP_HEIGHT = 64
EYE_CROP_WIDTH = 96
FACE_GEOM_DIM = 8


def yaw_pitch_to_vector(yaw_pitch: torch.Tensor) -> torch.Tensor:
    """Convert (..., 2) [yaw, pitch] radians to unit 3D gaze direction vectors."""
    yaw = yaw_pitch[..., 0]
    pitch = yaw_pitch[..., 1]
    cos_p = torch.cos(pitch)
    gx = -cos_p * torch.sin(yaw)
    gy = -torch.sin(pitch)
    gz = -cos_p * torch.cos(yaw)
    vec = torch.stack((gx, gy, gz), dim=-1)
    return F.normalize(vec, p=2, dim=-1, eps=1e-7)


def vector_to_yaw_pitch_np(vec: np.ndarray) -> np.ndarray:
    """Convert normalized 3D gaze vector(s) [..., 3] (cam-facing -Z) to [yaw, pitch] radians."""
    arr = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-7)
    gx, gy, gz = arr[..., 0], arr[..., 1], arr[..., 2]
    pitch = np.arcsin(np.clip(-gy, -1.0 + 1e-6, 1.0 - 1e-6))
    yaw = np.arctan2(-gx, -gz)
    return np.stack((yaw, pitch), axis=-1).astype(np.float32)


def angular_error_deg(pred_yaw_pitch: torch.Tensor, target_yaw_pitch: torch.Tensor) -> torch.Tensor:
    """Compute geodesic angular error in degrees between predicted and target [yaw, pitch]."""
    u_pred = yaw_pitch_to_vector(pred_yaw_pitch)
    u_true = yaw_pitch_to_vector(target_yaw_pitch)
    cross_norm = torch.linalg.norm(torch.cross(u_pred, u_true, dim=-1), dim=-1)
    dots = torch.sum(u_pred * u_true, dim=-1)
    return torch.atan2(cross_norm, dots) * (180.0 / math.pi)


class _SqueezeExcite(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class _DepthwiseSeparableBlock(nn.Module):
    """MobileNet-style depthwise separable conv + BatchNorm + SiLU + optional SE."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.se = _SqueezeExcite(in_ch) if use_se else nn.Identity()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.use_res = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.dw(x)))
        out = self.se(out)
        out = F.silu(self.bn2(self.pw(out)))
        return x + out if self.use_res else out


class LightweightEyeEncoder(nn.Module):
    """Shared lightweight depthwise-separable CNN encoding 64x96 eye crop -> 128D."""

    def __init__(self, emb_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _DepthwiseSeparableBlock(24, 32, stride=1, use_se=False),
            _DepthwiseSeparableBlock(32, 48, stride=2, use_se=True),
            _DepthwiseSeparableBlock(48, 48, stride=1, use_se=True),
            _DepthwiseSeparableBlock(48, 96, stride=2, use_se=True),
            _DepthwiseSeparableBlock(96, 128, stride=2, use_se=True),
        )
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )

    def forward(self, eye_img: torch.Tensor) -> torch.Tensor:
        x = self.stem(eye_img)
        x = self.blocks(x)
        return self.proj(x)


class MobileNetV3SmallEyeEncoder(nn.Module):
    """Transfer-learning eye encoder using torchvision MobileNetV3-Small features."""

    def __init__(self, emb_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import torchvision.models as tv_models
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for backbone='mobilenet_v3_small'. "
                "Use backbone='ds_cnn' locally or run in Google Colab."
            ) from exc

        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = tv_models.mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(576, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )

    def forward(self, eye_img: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(eye_img))


@dataclass(frozen=True)
class ARGUSGazeNetConfig:
    """Configuration for ARGUS-GazeNet model variants."""

    backbone: str = "ds_cnn"  # "ds_cnn" (zero extra deps) or "mobilenet_v3_small"
    pretrained_backbone: bool = False
    eye_emb_dim: int = 128
    geom_dim: int = FACE_GEOM_DIM
    geom_emb_dim: int = 32
    fusion_hidden_dim: int = 128
    dropout: float = 0.2
    eye_height: int = EYE_CROP_HEIGHT
    eye_width: int = EYE_CROP_WIDTH


class ARGUSGazeNet(nn.Module):
    """Lightweight dual-eye + facial geometry CNN predicting continuous [yaw, pitch] rad."""

    def __init__(self, config: Optional[ARGUSGazeNetConfig] = None) -> None:
        super().__init__()
        self.config = config or ARGUSGazeNetConfig()
        if self.config.backbone == "ds_cnn":
            self.eye_encoder: nn.Module = LightweightEyeEncoder(emb_dim=self.config.eye_emb_dim)
        elif self.config.backbone == "mobilenet_v3_small":
            self.eye_encoder = MobileNetV3SmallEyeEncoder(
                emb_dim=self.config.eye_emb_dim,
                pretrained=self.config.pretrained_backbone,
            )
        else:
            raise ValueError(f"Unsupported backbone: {self.config.backbone!r}")

        self.geom_encoder = nn.Sequential(
            nn.Linear(self.config.geom_dim, self.config.geom_emb_dim),
            nn.LayerNorm(self.config.geom_emb_dim),
            nn.SiLU(),
            nn.Linear(self.config.geom_emb_dim, self.config.geom_emb_dim),
            nn.SiLU(),
        )

        fused_in = self.config.eye_emb_dim * 2 + self.config.geom_emb_dim
        self.head = nn.Sequential(
            nn.Linear(fused_in, self.config.fusion_hidden_dim),
            nn.LayerNorm(self.config.fusion_hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fusion_hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def encode_features(
        self,
        left_eye: torch.Tensor,
        right_eye: torch.Tensor,
        face_geom: torch.Tensor,
    ) -> torch.Tensor:
        """Return fused encoder representation (288D = left_emb + right_emb + geom_emb)."""
        left_emb = self.eye_encoder(left_eye)
        # Mirror right eye horizontally into canonical nasal->temporal orientation
        right_emb = self.eye_encoder(torch.flip(right_eye, dims=[-1]))
        geom_emb = self.geom_encoder(face_geom)
        return torch.cat((left_emb, right_emb, geom_emb), dim=-1)

    def forward(
        self,
        left_eye: torch.Tensor,
        right_eye: torch.Tensor,
        face_geom: torch.Tensor,
    ) -> torch.Tensor:
        """Predict continuous gaze [yaw_rad, pitch_rad] for a batch."""
        fused = self.encode_features(left_eye, right_eye, face_geom)
        return self.head(fused)


class LandmarkGazeMLP(nn.Module):
    """Lightweight baseline MLP predicting [yaw_rad, pitch_rad] from MediaPipe landmarks."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def save_gazenet_checkpoint(
    path: Path,
    *,
    model: ARGUSGazeNet,
    metrics: Optional[Dict[str, Any]] = None,
    epoch: int = 0,
) -> Path:
    """Save ARGUS-GazeNet checkpoint with primitive config metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    payload = {
        "format_version": "nrl_argus_gazenet_ckpt_v1",
        "epoch": int(epoch),
        "state_dict": model.state_dict(),
        "config": {
            "backbone": cfg.backbone,
            "pretrained_backbone": False,
            "eye_emb_dim": int(cfg.eye_emb_dim),
            "geom_dim": int(cfg.geom_dim),
            "geom_emb_dim": int(cfg.geom_emb_dim),
            "fusion_hidden_dim": int(cfg.fusion_hidden_dim),
            "dropout": float(cfg.dropout),
            "eye_height": int(cfg.eye_height),
            "eye_width": int(cfg.eye_width),
        },
        "metrics": metrics or {},
    }
    torch.save(payload, out)
    return out


def load_gazenet_checkpoint(path: Path) -> Tuple[ARGUSGazeNet, Dict[str, Any]]:
    """Load ARGUS-GazeNet checkpoint safely on CPU with weights_only=True."""
    ckpt = Path(path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"ARGUS-GazeNet checkpoint not found: {ckpt}")
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "config" not in payload:
        raise ValueError(f"Invalid ARGUS-GazeNet checkpoint payload: {ckpt}")
    cfg = ARGUSGazeNetConfig(**payload["config"])
    model = ARGUSGazeNet(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
