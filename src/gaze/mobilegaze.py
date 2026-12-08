"""Pretrained MobileGaze (yakhyo/gaze-estimation, MIT License) lightweight PyTorch/ONNX adapters.

Does NOT require torchvision or onnxruntime at import time. Falls back cleanly
when weights are not yet downloaded locally and never auto-promotes unvalidated backends.
"""

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

MOBILEGAZE_LICENSE = "MIT (https://github.com/yakhyo/gaze-estimation)"
MOBILEGAZE_INPUT_SIZE = 448
MOBILEGAZE_BINS = 90
MOBILEGAZE_BIN_WIDTH_DEG = 4.0
MOBILEGAZE_ANGLE_OFFSET_DEG = 180.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MOBILEGAZE_WEIGHT_SPECS: Dict[str, Dict[str, str]] = {
    "mobilenetv2": {
        "url": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobilenetv2.pt",
        "filename": "mobilenetv2.pt",
        "arch": "mobilenetv2",
        "license": "MIT",
    },
    "mobilenetv2_onnx": {
        "url": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobilenetv2_gaze.onnx",
        "filename": "mobilenetv2_gaze.onnx",
        "arch": "mobilenetv2",
        "license": "MIT",
    },
    "mobileone_s0": {
        "url": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0.pt",
        "filename": "mobileone_s0.pt",
        "arch": "mobileone_s0",
        "license": "MIT",
    },
    "mobileone_s0_onnx": {
        "url": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx",
        "filename": "mobileone_s0_gaze.onnx",
        "arch": "mobileone_s0",
        "license": "MIT",
    },
}


def decode_mobilegaze_bins(
    logits_yaw: torch.Tensor,
    logits_pitch: torch.Tensor,
    *,
    bins: int = MOBILEGAZE_BINS,
    bin_width_deg: float = MOBILEGAZE_BIN_WIDTH_DEG,
    angle_offset_deg: float = MOBILEGAZE_ANGLE_OFFSET_DEG,
) -> Tuple[float, float]:
    """Decode MobileGaze 90-bin softmax expectation from degrees into [yaw_rad, pitch_rad]."""
    idx = torch.arange(bins, dtype=logits_yaw.dtype, device=logits_yaw.device)
    yaw_probs = torch.softmax(logits_yaw, dim=-1)
    pitch_probs = torch.softmax(logits_pitch, dim=-1)
    yaw_deg = float(torch.sum(yaw_probs * idx, dim=-1).item()) * bin_width_deg - angle_offset_deg
    pitch_deg = float(torch.sum(pitch_probs * idx, dim=-1).item()) * bin_width_deg - angle_offset_deg
    return math.radians(yaw_deg), math.radians(pitch_deg)


def extract_face_crop_for_mobilegaze(
    frame_bgr: np.ndarray,
    raw_face_landmarks: Any,
    *,
    input_size: int = MOBILEGAZE_INPUT_SIZE,
    margin_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """Extract normalized (3, 448, 448) RGB float32 face tensor from MediaPipe face landmarks."""
    if frame_bgr is None or frame_bgr.size == 0 or raw_face_landmarks is None:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    xs = [float(lm.x) * w_img for lm in raw_face_landmarks if math.isfinite(float(lm.x))]
    ys = [float(lm.y) * h_img for lm in raw_face_landmarks if math.isfinite(float(lm.y))]
    if len(xs) < 10 or len(ys) < 10:
        return None

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw, bh = x2 - x1, y2 - y1
    if bw < 16.0 or bh < 16.0:
        return None

    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * (1.0 + 2.0 * margin_ratio)
    ix1 = max(0, int(round(cx - 0.5 * side)))
    iy1 = max(0, int(round(cy - 0.5 * side)))
    ix2 = min(w_img, int(round(cx + 0.5 * side)))
    iy2 = min(h_img, int(round(cy + 0.5 * side)))
    if ix2 - ix1 < 16 or iy2 - iy1 < 16:
        return None

    crop_bgr = frame_bgr[iy1:iy2, ix1:ix2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


class _ConvBNReLU6(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, groups: int = 1) -> None:
        pad = (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


class _InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hid = int(round(inp * expand_ratio))
        layers = []
        if expand_ratio != 1:
            layers.append(_ConvBNReLU6(inp, hid, kernel=1))
        layers.extend(
            [
                _ConvBNReLU6(hid, hid, kernel=3, stride=stride, groups=hid),
                nn.Conv2d(hid, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileGazeMobileNetV2(nn.Module):
    """Pure-PyTorch MobileNetV2 gaze estimator compatible with yakhyo/gaze-estimation heads."""

    def __init__(self, num_bins: int = MOBILEGAZE_BINS) -> None:
        super().__init__()
        # Mirrors torchvision InvertedResidual layout (`features.*`) + `fc_yaw` / `fc_pitch`
        cfg = [
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]
        in_ch = 32
        layers: list[nn.Module] = [_ConvBNReLU6(3, in_ch, stride=2)]
        for t, c, n, s in cfg:
            for i in range(n):
                layers.append(_InvertedResidual(in_ch, c, s if i == 0 else 1, t))
                in_ch = c
        layers.append(_ConvBNReLU6(in_ch, 1280, kernel=1))
        self.features = nn.Sequential(*layers)
        self.fc_yaw = nn.Linear(1280, num_bins)
        self.fc_pitch = nn.Linear(1280, num_bins)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        pooled = torch.mean(feat, dim=(2, 3))
        return self.fc_yaw(pooled), self.fc_pitch(pooled)


class _DepthwiseSeparableFused(nn.Module):
    """Lightweight MobileOne-S0 fused inference block (depthwise + pointwise + ReLU)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=True),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class MobileGazeMobileOneS0(nn.Module):
    """Pure-PyTorch MobileOne-S0 style dual-head (yaw/pitch bins) inference skeleton."""

    def __init__(self, num_bins: int = MOBILEGAZE_BINS) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, 2, 1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            _DepthwiseSeparableFused(48, 48, stride=2),
            _DepthwiseSeparableFused(48, 128, stride=2),
            _DepthwiseSeparableFused(128, 256, stride=2),
            _DepthwiseSeparableFused(256, 1024, stride=2),
        )
        self.fc_yaw = nn.Linear(1024, num_bins)
        self.fc_pitch = nn.Linear(1024, num_bins)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.stages(self.stem(x))
        pooled = torch.mean(feat, dim=(2, 3))
        return self.fc_yaw(pooled), self.fc_pitch(pooled)


def load_mobilegaze_pytorch_checkpoint(
    checkpoint_path: Path,
    arch: str = "mobilenetv2",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Safely load MobileGaze PyTorch weights with weights_only=True & key verification."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"MobileGaze checkpoint not found: {ckpt}")
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Invalid MobileGaze state_dict in {ckpt}")

    clean_sd = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in sd.items()
    }
    if arch == "mobilenetv2":
        model: nn.Module = MobileGazeMobileNetV2()
    elif arch == "mobileone_s0":
        model = MobileGazeMobileOneS0()
    else:
        raise ValueError(f"Unsupported MobileGaze PyTorch arch: {arch!r}")

    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    # Require the core classification heads and backbone weights to actually match
    head_keys = {"fc_yaw.weight", "fc_yaw.bias", "fc_pitch.weight", "fc_pitch.bias"}
    if not head_keys.issubset(set(clean_sd.keys())):
        raise ValueError(
            f"Checkpoint {ckpt.name} lacks MobileGaze yaw/pitch heads (found sample keys: {list(clean_sd.keys())[:6]})"
        )
    if len(missing) > 4:
        raise ValueError(f"Checkpoint {ckpt.name} mismatched {arch}: missing={missing[:5]}")
    model.eval()
    return model, {
        "arch": arch,
        "checkpoint": str(ckpt),
        "license": MOBILEGAZE_LICENSE,
        "input_size": MOBILEGAZE_INPUT_SIZE,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def load_mobilegaze_onnx_session(onnx_path: Path) -> Any:
    """Load MobileGaze ONNX model cleanly if onnxruntime is installed."""
    p = Path(onnx_path)
    if not p.is_file():
        raise FileNotFoundError(f"MobileGaze ONNX model not found: {p}")
    import onnxruntime as ort

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    return sess
