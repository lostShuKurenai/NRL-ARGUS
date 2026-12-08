"""Experimental ARGUS-GazeNet V3: Shared SE-DSCNN + Eye Interaction + Uncertainty Estimation.

Research architecture only — does NOT replace deployed ARGUSGazeNet V2/Stage B checkpoints.
"""

from dataclasses import dataclass, asdict
import io
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gaze.gaze_net import (
    EYE_CROP_HEIGHT,
    EYE_CROP_WIDTH,
    FACE_GEOM_DIM,
    _DepthwiseSeparableBlock,
    angular_error_deg,
    count_parameters,
)


@dataclass(frozen=True)
class ARGUSGazeNetV3Config:
    """Configuration for experimental ARGUS-GazeNet V3."""

    eye_height: int = EYE_CROP_HEIGHT
    eye_width: int = EYE_CROP_WIDTH
    geom_dim: int = FACE_GEOM_DIM
    eye_emb_dim: int = 96
    geom_emb_dim: int = 32
    dropout: float = 0.15


class SharedSEEyeEncoderV3(nn.Module):
    """Shared lightweight depthwise-separable + Squeeze-Excitation eye encoder."""

    def __init__(self, emb_dim: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DepthwiseSeparableBlock(24, 32, stride=2, use_se=True),
            _DepthwiseSeparableBlock(32, 64, stride=2, use_se=True),
            _DepthwiseSeparableBlock(64, 96, stride=2, use_se=True),
            _DepthwiseSeparableBlock(96, 128, stride=1, use_se=True),
        )
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, emb_dim),
            nn.Hardswish(),
        )

    def forward(self, eye_img: torch.Tensor) -> torch.Tensor:
        return self.proj(self.blocks(self.stem(eye_img)))


class ARGUSGazeNetV3(nn.Module):
    """Dual-eye shared SE encoder with [eL, eR, |eL-eR|] interaction, residual & uncertainty."""

    def __init__(self, config: Optional[ARGUSGazeNetV3Config] = None) -> None:
        super().__init__()
        self.config = config or ARGUSGazeNetV3Config()
        e_dim = self.config.eye_emb_dim
        g_dim = self.config.geom_emb_dim

        self.eye_encoder = SharedSEEyeEncoderV3(emb_dim=e_dim)
        self.geom_encoder = nn.Sequential(
            nn.Linear(self.config.geom_dim, g_dim),
            nn.LayerNorm(g_dim),
            nn.SiLU(),
        )
        # Base residual head from facial geometry alone (prior anchor for head motion)
        self.geom_prior_head = nn.Linear(g_dim, 2)

        fused_dim = 3 * e_dim + g_dim  # [eL, eR, |eL - eR|, geom_emb]
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.residual_head = nn.Linear(64, 2)
        self.log_var_head = nn.Linear(64, 2)

    def forward_with_uncertainty(
        self,
        left_eye: torch.Tensor,
        right_eye: torch.Tensor,
        face_geom: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pred_yaw_pitch_rad, log_var)` with clamped aleatoric uncertainty."""
        e_l = self.eye_encoder(left_eye)
        e_r = self.eye_encoder(right_eye)
        e_diff = torch.abs(e_l - e_r)
        g_emb = self.geom_encoder(face_geom)

        prior_yp = self.geom_prior_head(g_emb)
        h = self.fusion(torch.cat((e_l, e_r, e_diff, g_emb), dim=1))
        pred_yp = prior_yp + self.residual_head(h)
        log_var = torch.clamp(self.log_var_head(h), min=-8.0, max=4.0)
        return pred_yp, log_var

    def forward(
        self,
        left_eye: torch.Tensor,
        right_eye: torch.Tensor,
        face_geom: torch.Tensor,
    ) -> torch.Tensor:
        """Standard point-prediction signature compatible with CPU/ONNX pipelines."""
        pred_yp, _ = self.forward_with_uncertainty(left_eye, right_eye, face_geom)
        return pred_yp


def gazenet_v3_uncertainty_loss(
    pred_yp: torch.Tensor,
    log_var: torch.Tensor,
    target_yp: torch.Tensor,
    *,
    teacher_yp: Optional[torch.Tensor] = None,
    distill_weight: float = 0.25,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL + geodesic angular alignment + optional distillation."""
    sq_err = (pred_yp - target_yp) ** 2
    nll = 0.5 * torch.mean(torch.exp(-log_var) * sq_err + log_var)
    geo = torch.mean(angular_error_deg(pred_yp, target_yp) * (math.pi / 180.0))
    loss = nll + 0.5 * geo
    if teacher_yp is not None and distill_weight > 0.0:
        loss = loss + float(distill_weight) * F.smooth_l1_loss(pred_yp, teacher_yp.detach(), beta=0.03)
    return loss


def save_gazenet_v3_checkpoint(
    path: Path,
    *,
    model: ARGUSGazeNetV3,
    metrics: Optional[Dict[str, Any]] = None,
    epoch: int = 0,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": "nrl_argus_gazenet_v3_exp",
            "backbone": "se_ds_cnn_v3",
            "config": asdict(model.config),
            "epoch": int(epoch),
            "metrics": metrics or {},
            "state_dict": model.state_dict(),
        },
        p,
    )


def load_gazenet_v3_checkpoint(path: Path) -> Tuple[ARGUSGazeNetV3, Dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = ARGUSGazeNetV3Config(**payload["config"])
    model = ARGUSGazeNetV3(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def _serialized_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(len(buf.getvalue()) / 1024.0, 2)


def benchmark_v3_fp32_vs_int8_and_onnx(
    model: ARGUSGazeNetV3,
    *,
    n_iters: int = 40,
) -> Dict[str, Any]:
    """Compare FP32 vs dynamic INT8 quantized CPU latency, serialized KB, parity & ONNX check."""
    model.eval()
    le = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    re = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    fg = torch.randn(1, FACE_GEOM_DIM)

    with torch.no_grad():
        y_fp32 = model(le, re, fg)
        # Warmup
        _ = model(le, re, fg)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(le, re, fg)
        fp32_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters

    # Dynamic INT8 quantization on Linear fusion/head layers (CPU optimization study)
    q_model = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    q_model.eval()
    with torch.no_grad():
        y_int8 = q_model(le, re, fg)
        _ = q_model(le, re, fg)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = q_model(le, re, fg)
        int8_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters

    parity_deg = float(angular_error_deg(y_fp32, y_int8)[0].item())

    # Check ONNX export feasibility gracefully without requiring onnx runtime
    onnx_feasible = False
    onnx_error: Optional[str] = None
    try:
        import onnx  # noqa: F401
        buf = io.BytesIO()
        torch.onnx.export(
            model,
            (le, re, fg),
            buf,
            input_names=["left_eye", "right_eye", "face_geom"],
            output_names=["yaw_pitch_rad"],
            opset_version=17,
        )
        onnx_feasible = True
    except Exception as exc:
        onnx_error = str(exc)

    return {
        "parameters": count_parameters(model),
        "fp32_state_kb": _serialized_size_kb(model),
        "int8_dynamic_state_kb": _serialized_size_kb(q_model),
        "fp32_cpu_ms": round(fp32_ms, 3),
        "int8_cpu_ms": round(int8_ms, 3),
        "fp32_vs_int8_parity_deg": round(parity_deg, 5),
        "onnx_export_feasible_in_env": onnx_feasible,
        "onnx_note": onnx_error,
    }
