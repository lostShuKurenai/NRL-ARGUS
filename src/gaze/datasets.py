"""Dataset adapters, coordinate normalization, eye preprocessing, and participant splits."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.gaze.gaze_net import (
    EYE_CROP_HEIGHT,
    EYE_CROP_WIDTH,
    FACE_GEOM_DIM,
    vector_to_yaw_pitch_np,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass(frozen=True)
class GazeSampleMetadata:
    """Metadata for one gaze sample prior to/during tensor loading."""

    sample_id: str
    participant_id: str
    dataset_name: str
    yaw_rad: float
    pitch_rad: float
    face_geom: np.ndarray
    left_eye_path: Optional[Path] = None
    right_eye_path: Optional[Path] = None


def normalize_eth_xgaze_label(pitch_yaw_rad: Sequence[float]) -> Tuple[float, float]:
    """Convert ETH-XGaze [pitch, yaw] radians to canonical [yaw, pitch] radians."""
    pitch = float(pitch_yaw_rad[0])
    yaw = float(pitch_yaw_rad[1])
    return yaw, pitch


def normalize_mpiigaze_vector(gaze_vec_3d: Sequence[float]) -> Tuple[float, float]:
    """Convert MPIIGaze/MPIIFaceGaze 3D normalized vector (gx, gy, gz) to [yaw, pitch] rad."""
    arr = np.asarray(gaze_vec_3d, dtype=np.float32)
    # MPIIFaceGaze normalized space uses -Z toward camera or +Z away depending on convention;
    # ensure camera-facing -Z for canonical spherical mapping.
    if arr[2] > 0:
        arr = -arr
    yp = vector_to_yaw_pitch_np(arr)
    return float(yp[0]), float(yp[1])


def normalize_gaze360_vector(gaze_vec_3d: Sequence[float]) -> Tuple[float, float]:
    """Convert Gaze360 Eye Coord vector (+Y up, +X left, -Z camera) to [yaw, pitch] rad."""
    arr = np.asarray(gaze_vec_3d, dtype=np.float32)
    yp = vector_to_yaw_pitch_np(arr)
    return float(yp[0]), float(yp[1])


def normalize_gazecapture_target(
    dot_x_cam_cm: float,
    dot_y_cam_cm: float,
    approx_distance_cm: float = 45.0,
) -> Tuple[float, float]:
    """Convert GazeCapture screen target (cm relative to front camera) to [yaw, pitch] rad."""
    dist = max(10.0, float(approx_distance_cm))
    # Screen +X (right of device) -> user looks toward camera +X; +Y down -> pitch downward
    vec = np.array([float(dot_x_cam_cm), float(dot_y_cam_cm), -dist], dtype=np.float32)
    yp = vector_to_yaw_pitch_np(vec)
    return float(yp[0]), float(yp[1])


def preprocess_eye_crop(
    image_bgr_or_rgb: np.ndarray,
    *,
    is_bgr: bool = True,
    target_width: int = EYE_CROP_WIDTH,
    target_height: int = EYE_CROP_HEIGHT,
) -> np.ndarray:
    """Resize and ImageNet-normalize an eye crop into CHW float32 (3, H, W)."""
    if image_bgr_or_rgb is None or image_bgr_or_rgb.size == 0:
        raise ValueError("Empty eye crop image")
    img = image_bgr_or_rgb
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif is_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def augment_eye_crop_uint8(
    image_rgb: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply realistic webcam lighting, noise, blur, and compression augmentation (RGB uint8)."""
    gen = rng or np.random.default_rng()
    out = image_rgb.astype(np.float32)

    # Brightness & contrast jitter (indoor lighting shifts)
    alpha = float(gen.uniform(0.78, 1.22))
    beta = float(gen.uniform(-22.0, 22.0))
    out = np.clip(out * alpha + beta, 0.0, 255.0)

    # Mild gamma shift
    gamma = float(gen.uniform(0.85, 1.20))
    out = np.clip(((out / 255.0) ** gamma) * 255.0, 0.0, 255.0)

    # Sensor Gaussian noise
    if gen.random() < 0.6:
        sigma = float(gen.uniform(1.5, 6.0))
        out = np.clip(out + gen.normal(0.0, sigma, size=out.shape), 0.0, 255.0)

    out_u8 = out.astype(np.uint8)
    # Mild defocus blur
    if gen.random() < 0.35:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), sigmaX=float(gen.uniform(0.4, 0.9)))

    # Mild MJPG compression / down-up resolution degradation
    if gen.random() < 0.35:
        h, w = out_u8.shape[:2]
        small = cv2.resize(out_u8, (max(16, w // 2), max(12, h // 2)), interpolation=cv2.INTER_AREA)
        out_u8 = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return out_u8


class GazeDatasetAdapter(ABC):
    """Abstract adapter normalizing external gaze datasets into canonical ARGUS-GazeNet format."""

    dataset_name: str = "unknown"

    @abstractmethod
    def inspect_root(self, root_dir: Path) -> Dict[str, Any]:
        """Inspect local dataset directory without downloading or copying entire datasets."""


class GazeCaptureAdapter(GazeDatasetAdapter):
    """Adapter for MIT GazeCapture directory layout (frames/, dotInfo.json, apple*Eye.json)."""

    dataset_name = "GazeCapture"

    def inspect_root(self, root_dir: Path) -> Dict[str, Any]:
        root = Path(root_dir)
        if not root.exists():
            return {"dataset": self.dataset_name, "present": False, "subject_count": 0}
        subjects = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "dotInfo.json").is_file())
        return {
            "dataset": self.dataset_name,
            "present": len(subjects) > 0,
            "subject_count": len(subjects),
            "sample_subjects": subjects[:5],
        }


class ETHXGazeAdapter(GazeDatasetAdapter):
    """Adapter for ETH-XGaze (.h5 subject shards or .label files)."""

    dataset_name = "ETH-XGaze"

    def inspect_root(self, root_dir: Path) -> Dict[str, Any]:
        root = Path(root_dir)
        if not root.exists():
            return {"dataset": self.dataset_name, "present": False, "h5_files": 0, "label_files": 0}
        h5_files = sorted(root.rglob("*.h5"))
        label_files = sorted(root.rglob("*.label"))
        return {
            "dataset": self.dataset_name,
            "present": bool(h5_files or label_files),
            "h5_files": len(h5_files),
            "label_files": len(label_files),
        }


def resolve_mpiifacegaze_data_root(root_dir: Path) -> Optional[Path]:
    """Locate the directory containing pXX/pXX.txt inside raw or nested MPIIFaceGaze extractions."""
    root = Path(root_dir)
    if not root.is_dir():
        return None
    candidates = [
        root,
        root / "Data",
        root / "MPIIFaceGaze",
        root / "MPIIFaceGaze" / "Data",
    ]
    for cand in candidates:
        if not cand.is_dir():
            continue
        pdirs = [
            p
            for p in cand.iterdir()
            if p.is_dir()
            and not p.name.startswith((".", "__"))
            and p.name.startswith("p")
            and p.name[1:].isdigit()
            and (p / f"{p.name}.txt").is_file()
        ]
        if pdirs:
            return cand
    return None


class MPIIFaceGazeAdapter(GazeDatasetAdapter):
    """Adapter for MPIIGaze / MPIIFaceGaze (p00..p14 folders + pXX.txt + Calibration/)."""

    dataset_name = "MPIIFaceGaze"

    def inspect_root(self, root_dir: Path) -> Dict[str, Any]:
        root = Path(root_dir)
        if not root.exists():
            return {"dataset": self.dataset_name, "present": False, "participants": []}
        resolved = resolve_mpiifacegaze_data_root(root)
        if resolved is None:
            return {"dataset": self.dataset_name, "present": False, "participant_count": 0, "participants": []}
        parts = sorted(
            p.name
            for p in resolved.iterdir()
            if p.is_dir() and p.name.startswith("p") and p.name[1:].isdigit() and (p / f"{p.name}.txt").is_file()
        )
        return {
            "dataset": self.dataset_name,
            "present": len(parts) > 0,
            "resolved_root": str(resolved),
            "participant_count": len(parts),
            "participants": parts,
        }

    @staticmethod
    def parse_annotation_line(line: str, participant_id: str) -> Dict[str, Any]:
        """Parse one MPIIFaceGaze pXX.txt line into canonical landmarks, head pose, and gaze."""
        parts = line.strip().split()
        if len(parts) < 28:
            raise ValueError(f"Expected >= 28 fields in MPIIFaceGaze annotation, got {len(parts)}")
        coords = [float(v) for v in parts[3:15]]
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("Non-finite facial landmark coordinates")
        landmarks_6 = np.array(coords, dtype=np.float32).reshape(6, 2)

        pose_vals = [float(v) for v in parts[15:21]]
        fc = np.array([float(parts[21]), float(parts[22]), float(parts[23])], dtype=np.float32)
        gt = np.array([float(parts[24]), float(parts[25]), float(parts[26])], dtype=np.float32)
        if not (np.all(np.isfinite(pose_vals)) and np.all(np.isfinite(fc)) and np.all(np.isfinite(gt))):
            raise ValueError("Non-finite pose or 3D gaze coordinates")
        gaze_vec = gt - fc
        if float(np.linalg.norm(gaze_vec)) < 1e-3:
            raise ValueError("Degenerate 3D gaze vector")
        yaw, pitch = normalize_mpiigaze_vector(gaze_vec)
        return {
            "image_rel_path": parts[0],
            "participant_id": participant_id,
            "screen_xy_px": (float(parts[1]), float(parts[2])),
            "landmarks_6": landmarks_6,
            "head_rvec": np.array(pose_vals[:3], dtype=np.float32),
            "head_tvec": np.array(pose_vals[3:6], dtype=np.float32),
            "yaw_rad": yaw,
            "pitch_rad": pitch,
            "eval_eye": parts[27],
        }


class Gaze360Adapter(GazeDatasetAdapter):
    """Adapter for Gaze360 (metadata.mat + imgs/) filtering frontal hemisphere for cursor use."""

    dataset_name = "Gaze360"

    def inspect_root(self, root_dir: Path) -> Dict[str, Any]:
        root = Path(root_dir)
        mat_path = root / "metadata.mat"
        return {
            "dataset": self.dataset_name,
            "present": mat_path.is_file(),
            "metadata_mat": str(mat_path) if mat_path.is_file() else None,
        }

    @staticmethod
    def is_frontal_webcam_compatible(yaw_rad: float, max_abs_yaw_deg: float = 65.0) -> bool:
        """Filter extreme 360-degree rear-facing angles unsuitable for front webcam cursor use."""
        return abs(math.degrees(float(yaw_rad))) <= max_abs_yaw_deg


DATASET_ADAPTERS: Dict[str, GazeDatasetAdapter] = {
    "gazecapture": GazeCaptureAdapter(),
    "eth_xgaze": ETHXGazeAdapter(),
    "mpiifacegaze": MPIIFaceGazeAdapter(),
    "gaze360": Gaze360Adapter(),
}


def split_participants_disjoint(
    participant_ids: Sequence[str],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Create participant-independent train/val/test splits (zero subject overlap)."""
    unique = sorted(set(str(p) for p in participant_ids))
    if len(unique) < 3:
        raise ValueError(f"Need >= 3 participants for disjoint train/val/test split, got {len(unique)}")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_val = max(1, round(n * val_frac))
    n_test = max(1, n - round(n * train_frac) - n_val)
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test
    return {
        "train": sorted(unique[:n_train]),
        "val": sorted(unique[n_train : n_train + n_val]),
        "test": sorted(unique[n_train + n_val :]),
    }


def subsample_pilot_indices(
    participant_indices: Sequence[int],
    max_samples: Optional[int],
    *,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically cap a split to `max_samples` (e.g. 20k-50k pilot) if requested."""
    idx = np.asarray(participant_indices, dtype=np.int64)
    if max_samples is None or max_samples <= 0 or len(idx) <= max_samples:
        return idx
    rng = np.random.default_rng(seed)
    chosen = rng.choice(idx, size=int(max_samples), replace=False)
    return np.sort(chosen)


class InMemoryGazeDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed RGB uint8 eye crops + 8D face geometry + [yaw, pitch]."""

    def __init__(
        self,
        left_eyes_rgb: np.ndarray,
        right_eyes_rgb: np.ndarray,
        face_geom: np.ndarray,
        yaw_pitch: np.ndarray,
        *,
        participant_ids: Optional[Sequence[str]] = None,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.left_eyes = np.asarray(left_eyes_rgb, dtype=np.uint8)
        self.right_eyes = np.asarray(right_eyes_rgb, dtype=np.uint8)
        self.face_geom = np.asarray(face_geom, dtype=np.float32)
        self.yaw_pitch = np.asarray(yaw_pitch, dtype=np.float32)
        self.participant_ids = (
            [str(p) for p in participant_ids]
            if participant_ids is not None
            else ["unknown"] * len(self.yaw_pitch)
        )
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        n = len(self.yaw_pitch)
        if not (len(self.left_eyes) == len(self.right_eyes) == len(self.face_geom) == n):
            raise ValueError("Mismatched array lengths in InMemoryGazeDataset")
        if self.face_geom.ndim != 2 or self.face_geom.shape[1] != FACE_GEOM_DIM:
            raise ValueError(f"Expected face_geom shape (N, {FACE_GEOM_DIM}), got {self.face_geom.shape}")

    def __len__(self) -> int:
        return len(self.yaw_pitch)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        le = self.left_eyes[idx]
        re = self.right_eyes[idx]
        if self.augment:
            le = augment_eye_crop_uint8(le, self.rng)
            re = augment_eye_crop_uint8(re, self.rng)
        le_t = torch.from_numpy(preprocess_eye_crop(le, is_bgr=False))
        re_t = torch.from_numpy(preprocess_eye_crop(re, is_bgr=False))
        fg_t = torch.from_numpy(self.face_geom[idx].copy())
        yp_t = torch.from_numpy(self.yaw_pitch[idx].copy())
        return le_t, re_t, fg_t, yp_t


def load_prepared_gaze_npz(
    npz_path: Path,
    *,
    pilot_max_train: Optional[int] = None,
    pilot_max_val: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load preprocessed participant-split NPZ shards for training & evaluation."""
    data = np.load(Path(npz_path), allow_pickle=False)
    out: Dict[str, Any] = {}
    for split in ("train", "val", "test"):
        if f"yaw_pitch_{split}" not in data:
            continue
        n_total = len(data[f"yaw_pitch_{split}"])
        idx = np.arange(n_total, dtype=np.int64)
        if split == "train" and pilot_max_train is not None:
            idx = subsample_pilot_indices(idx, pilot_max_train, seed=seed)
        elif split == "val" and pilot_max_val is not None:
            idx = subsample_pilot_indices(idx, pilot_max_val, seed=seed + 1)
        pids = (
            data[f"participant_id_{split}"][idx]
            if f"participant_id_{split}" in data
            else None
        )
        out[split] = InMemoryGazeDataset(
            data[f"left_eye_{split}"][idx],
            data[f"right_eye_{split}"][idx],
            data[f"face_geom_{split}"][idx],
            data[f"yaw_pitch_{split}"][idx],
            participant_ids=pids,
            augment=(split == "train"),
            seed=seed,
        )
    return out


def _crop_eye_patch_rgb(
    image_rgb: np.ndarray,
    corner_a: np.ndarray,
    corner_b: np.ndarray,
    *,
    target_w: int = EYE_CROP_WIDTH,
    target_h: int = EYE_CROP_HEIGHT,
) -> Optional[np.ndarray]:
    """Extract genuine RGB eye crop around two eye-corner landmarks, or None if invalid."""
    h_img, w_img = image_rgb.shape[:2]
    eye_span = float(np.linalg.norm(corner_b - corner_a))
    if not math.isfinite(eye_span) or eye_span < 8.0:
        return None
    cx = 0.5 * float(corner_a[0] + corner_b[0])
    cy = 0.5 * float(corner_a[1] + corner_b[1])
    box_w = max(16.0, 1.8 * eye_span)
    box_h = box_w * (float(target_h) / float(target_w))
    x1 = int(round(cx - 0.5 * box_w))
    y1 = int(round(cy - 0.5 * box_h))
    x2 = int(round(cx + 0.5 * box_w))
    y2 = int(round(cy + 0.5 * box_h))
    if x1 < 0 or y1 < 0 or x2 > w_img or y2 > h_img or (x2 - x1) < 8 or (y2 - y1) < 6:
        return None
    patch = image_rgb[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _rvec_to_euler_rad(rvec: np.ndarray) -> Tuple[float, float, float]:
    """Convert Rodrigues rotation vector to (yaw, pitch, roll) radians."""
    rmat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(rmat[2, 1], rmat[2, 2])
        yaw = math.atan2(-rmat[2, 0], sy)
        roll = math.atan2(rmat[1, 0], rmat[0, 0])
    else:
        pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
        yaw = math.atan2(-rmat[2, 0], sy)
        roll = 0.0
    return float(yaw), float(pitch), float(roll)


def preprocess_mpiifacegaze_to_npz(
    dataset_dir: Path,
    output_npz: Path,
    *,
    max_samples_per_participant: Optional[int] = None,
    seed: int = 42,
    stats_out: Optional[Path] = None,
    vis_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Convert genuine MPIIFaceGaze folders (p00..p14) into participant-split NPZ shards."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"MPIIFaceGaze directory not found: {root}")

    data_root = resolve_mpiifacegaze_data_root(root) or root
    participant_dirs = sorted(
        p
        for p in data_root.iterdir()
        if p.is_dir()
        and p.name.startswith("p")
        and p.name[1:].isdigit()
        and (p / f"{p.name}.txt").is_file()
    )
    if len(participant_dirs) < 3:
        raise ValueError(
            f"Need >= 3 participant folders with pXX.txt under {root}, found {len(participant_dirs)}"
        )

    rng = random.Random(seed)
    by_participant: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    rejected_counts: Dict[str, int] = {
        "parse_error": 0,
        "missing_or_corrupt_image": 0,
        "invalid_eye_crop": 0,
    }
    accepted_total = 0
    total_attempted = 0
    crop_brightness_means: List[float] = []
    crop_contrast_stds: List[float] = []
    crop_sharpness_vars: List[float] = []
    eye_spans_px: List[float] = []

    for pdir in participant_dirs:
        pid = pdir.name
        ann_lines = [ln for ln in (pdir / f"{pid}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if max_samples_per_participant is not None and len(ann_lines) > max_samples_per_participant:
            ann_lines = rng.sample(ann_lines, max_samples_per_participant)

        p_samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for line in ann_lines:
            total_attempted += 1
            try:
                parsed = MPIIFaceGazeAdapter.parse_annotation_line(line, pid)
            except Exception:
                rejected_counts["parse_error"] += 1
                continue

            img_path = pdir / parsed["image_rel_path"]
            bgr = cv2.imread(str(img_path))
            if bgr is None or bgr.size == 0:
                rejected_counts["missing_or_corrupt_image"] += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h_img, w_img = rgb.shape[:2]
            lm6 = parsed["landmarks_6"]

            # Order eyes by image X in unmirrored camera: smaller X = user's RIGHT eye, larger X = user's LEFT eye
            eye_pair_a = (lm6[0], lm6[1])
            eye_pair_b = (lm6[2], lm6[3])
            cx_a = 0.5 * float(eye_pair_a[0][0] + eye_pair_a[1][0])
            cx_b = 0.5 * float(eye_pair_b[0][0] + eye_pair_b[1][0])
            if cx_a <= cx_b:
                right_corners, left_corners = eye_pair_a, eye_pair_b
            else:
                left_corners, right_corners = eye_pair_a, eye_pair_b

            left_crop = _crop_eye_patch_rgb(rgb, left_corners[0], left_corners[1])
            right_crop = _crop_eye_patch_rgb(rgb, right_corners[0], right_corners[1])
            if left_crop is None or right_crop is None:
                rejected_counts["invalid_eye_crop"] += 1
                continue

            head_yaw, head_pitch, head_roll = _rvec_to_euler_rad(parsed["head_rvec"])
            # Anchor face_cx/face_cy to the 4 eye corners to match extract_live_eye_crops_and_geom exactly.
            face_cx = float(np.mean(lm6[:4, 0])) / float(w_img)
            face_cy = float(np.mean(lm6[:4, 1])) / float(h_img)
            left_center = 0.5 * (left_corners[0] + left_corners[1])
            right_center = 0.5 * (right_corners[0] + right_corners[1])
            inter_ocular = float(np.linalg.norm(left_center - right_center)) / float(w_img)
            left_span_px = float(np.linalg.norm(left_corners[1] - left_corners[0]))
            right_span_px = float(np.linalg.norm(right_corners[1] - right_corners[0]))
            left_w_norm = left_span_px / float(w_img)
            right_w_norm = right_span_px / float(w_img)

            geom_8d = np.array(
                [head_yaw, head_pitch, head_roll, face_cx, face_cy, inter_ocular, left_w_norm, right_w_norm],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(geom_8d)):
                rejected_counts["parse_error"] += 1
                continue

            for crop in (left_crop, right_crop):
                gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                crop_brightness_means.append(float(np.mean(gray)))
                crop_contrast_stds.append(float(np.std(gray)))
                crop_sharpness_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            eye_spans_px.extend([left_span_px, right_span_px])

            yp = np.array([parsed["yaw_rad"], parsed["pitch_rad"]], dtype=np.float32)
            p_samples.append((left_crop, right_crop, geom_8d, yp))
            accepted_total += 1

        if p_samples:
            by_participant[pid] = p_samples

    splits = split_participants_disjoint(list(by_participant.keys()), seed=seed)
    arrays: Dict[str, Any] = {}
    split_counts: Dict[str, int] = {}
    all_yp_list: List[np.ndarray] = []
    for split_name, pids in splits.items():
        le_l, re_l, fg_l, yp_l, pid_l = [], [], [], [], []
        for pid in pids:
            for le_c, re_c, fg_v, yp_v in by_participant[pid]:
                le_l.append(le_c)
                re_l.append(re_c)
                fg_l.append(fg_v)
                yp_l.append(yp_v)
                pid_l.append(pid)
        arrays[f"left_eye_{split_name}"] = np.stack(le_l) if le_l else np.empty((0, EYE_CROP_HEIGHT, EYE_CROP_WIDTH, 3), dtype=np.uint8)
        arrays[f"right_eye_{split_name}"] = np.stack(re_l) if re_l else np.empty((0, EYE_CROP_HEIGHT, EYE_CROP_WIDTH, 3), dtype=np.uint8)
        arrays[f"face_geom_{split_name}"] = np.stack(fg_l) if fg_l else np.empty((0, FACE_GEOM_DIM), dtype=np.float32)
        arrays[f"yaw_pitch_{split_name}"] = np.stack(yp_l) if yp_l else np.empty((0, 2), dtype=np.float32)
        arrays[f"participant_id_{split_name}"] = np.array(pid_l)
        split_counts[split_name] = len(yp_l)
        if yp_l:
            all_yp_list.extend(yp_l)

    out_path = Path(output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)

    tr_s, va_s, te_s = set(splits["train"]), set(splits["val"]), set(splits["test"])
    disjoint_ok = tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)
    yp_deg = np.degrees(np.stack(all_yp_list)) if all_yp_list else np.zeros((0, 2), dtype=np.float32)
    gaze_dist: Dict[str, Any] = {}
    if len(yp_deg) > 0:
        gaze_dist = {
            "yaw_deg_min": round(float(np.min(yp_deg[:, 0])), 2),
            "yaw_deg_max": round(float(np.max(yp_deg[:, 0])), 2),
            "yaw_deg_mean": round(float(np.mean(yp_deg[:, 0])), 2),
            "yaw_deg_std": round(float(np.std(yp_deg[:, 0])), 2),
            "pitch_deg_min": round(float(np.min(yp_deg[:, 1])), 2),
            "pitch_deg_max": round(float(np.max(yp_deg[:, 1])), 2),
            "pitch_deg_mean": round(float(np.mean(yp_deg[:, 1])), 2),
            "pitch_deg_std": round(float(np.std(yp_deg[:, 1])), 2),
        }

    crop_quality: Dict[str, Any] = {}
    if crop_brightness_means:
        crop_quality = {
            "mean_brightness_0_255": round(float(np.mean(crop_brightness_means)), 2),
            "mean_contrast_std": round(float(np.mean(crop_contrast_stds)), 2),
            "mean_laplacian_sharpness": round(float(np.mean(crop_sharpness_vars)), 2),
            "min_eye_span_px": round(float(np.min(eye_spans_px)), 2),
            "mean_eye_span_px": round(float(np.mean(eye_spans_px)), 2),
            "dark_crops_lt_25": int(sum(1 for v in crop_brightness_means if v < 25.0)),
            "low_sharpness_crops_lt_40": int(sum(1 for v in crop_sharpness_vars if v < 40.0)),
        }

    stats = {
        "dataset": "MPIIFaceGaze",
        "source_dir": str(data_root),
        "output_npz": str(out_path),
        "attempted_samples": total_attempted,
        "accepted_samples": accepted_total,
        "rejected_counts": rejected_counts,
        "participant_counts": {pid: len(samps) for pid, samps in sorted(by_participant.items())},
        "participant_splits": splits,
        "participant_split_verification": {
            "disjoint": disjoint_ok,
            "train_participants": len(tr_s),
            "val_participants": len(va_s),
            "test_participants": len(te_s),
        },
        "split_sample_counts": split_counts,
        "gaze_label_distribution": gaze_dist,
        "eye_crop_quality": crop_quality,
    }
    if stats_out is not None:
        Path(stats_out).parent.mkdir(parents=True, exist_ok=True)
        Path(stats_out).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    if vis_out is not None and split_counts.get("train", 0) > 0:
        # Pick up to 6 diverse train samples spanning multiple participants when available
        tr_pids = arrays["participant_id_train"]
        vis_indices: List[int] = []
        seen_pids = set()
        for idx_i, pid_val in enumerate(tr_pids):
            if str(pid_val) not in seen_pids:
                vis_indices.append(idx_i)
                seen_pids.add(str(pid_val))
            if len(vis_indices) >= 6:
                break
        if len(vis_indices) < min(6, len(tr_pids)):
            for idx_i in range(len(tr_pids)):
                if idx_i not in vis_indices:
                    vis_indices.append(idx_i)
                if len(vis_indices) >= 6:
                    break
        vis_idx_arr = np.array(vis_indices, dtype=np.int64)
        _save_gaze_sample_grid(
            arrays["left_eye_train"][vis_idx_arr],
            arrays["right_eye_train"][vis_idx_arr],
            arrays["yaw_pitch_train"][vis_idx_arr],
            arrays["participant_id_train"][vis_idx_arr],
            Path(vis_out),
        )
    return stats


def _save_gaze_sample_grid(
    left_crops_rgb: np.ndarray,
    right_crops_rgb: np.ndarray,
    yaw_pitch: np.ndarray,
    pids: Sequence[str],
    out_path: Path,
) -> None:
    """Save visual inspection grid of genuine left/right eye crops with yaw/pitch degree labels."""
    n = len(yaw_pitch)
    row_h, col_w = 88, 308
    canvas = np.full((n * row_h, col_w, 3), 24, dtype=np.uint8)
    for i in range(n):
        y0 = i * row_h + 10
        le_bgr = cv2.cvtColor(left_crops_rgb[i], cv2.COLOR_RGB2BGR)
        re_bgr = cv2.cvtColor(right_crops_rgb[i], cv2.COLOR_RGB2BGR)
        canvas[y0 : y0 + 64, 8 : 8 + 96] = re_bgr
        canvas[y0 : y0 + 64, 112 : 112 + 96] = le_bgr
        yd = math.degrees(float(yaw_pitch[i, 0]))
        pd = math.degrees(float(yaw_pitch[i, 1]))
        cv2.putText(
            canvas, f"{pids[i]}", (214, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1
        )
        cv2.putText(
            canvas, f"Y:{yd:+.1f}d", (214, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1
        )
        cv2.putText(
            canvas, f"P:{pd:+.1f}d", (214, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def extract_live_eye_crops_and_geom(
    frame_bgr: np.ndarray,
    face_landmarks: Sequence[Any],
    *,
    head_yaw_rad: float = 0.0,
    head_pitch_rad: float = 0.0,
    head_roll_rad: float = 0.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract live webcam left/right eye crops (96x64 RGB) and 8D face_geom matching MPIIFaceGaze.

    Uses unmirrored MediaPipe eye corners:
    - User's right eye (smaller image x): landmarks 33 (outer), 133 (inner)
    - User's left eye (larger image x): landmarks 362 (inner), 263 (outer)
    """
    if frame_bgr is None or frame_bgr.size == 0 or face_landmarks is None or len(face_landmarks) < 363:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def pt(idx: int) -> np.ndarray:
        lm = face_landmarks[idx]
        return np.array([float(lm.x) * w_img, float(lm.y) * h_img], dtype=np.float32)

    r_out, r_in = pt(33), pt(133)
    l_in, l_out = pt(362), pt(263)
    left_crop = _crop_eye_patch_rgb(rgb, l_in, l_out)
    right_crop = _crop_eye_patch_rgb(rgb, r_out, r_in)
    if left_crop is None or right_crop is None:
        return None

    pts_all = np.stack([r_out, r_in, l_in, l_out])
    face_cx = float(np.mean(pts_all[:, 0])) / float(w_img)
    face_cy = float(np.mean(pts_all[:, 1])) / float(h_img)
    l_ctr = 0.5 * (l_in + l_out)
    r_ctr = 0.5 * (r_out + r_in)
    inter_ocular = float(np.linalg.norm(l_ctr - r_ctr)) / float(w_img)
    left_w_norm = float(np.linalg.norm(l_out - l_in)) / float(w_img)
    right_w_norm = float(np.linalg.norm(r_in - r_out)) / float(w_img)
    geom_8d = np.array(
        [head_yaw_rad, head_pitch_rad, head_roll_rad, face_cx, face_cy, inter_ocular, left_w_norm, right_w_norm],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(geom_8d)):
        return None
    return left_crop, right_crop, geom_8d
