"""Intelligent real-time camera quality diagnostics & controlled eye-crop preprocessing experiments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

PREPROCESSING_VERSION_DEFAULT = "argus_eye_64x96_canthal_v3"
PREPROCESSING_VERSION_GAMMA_EXP = "argus_eye_64x96_gamma_v1_exp"
PREPROCESSING_VERSION_CLAHE_EXP = "argus_eye_64x96_clahe_v1_exp"
PREPROCESSING_VERSION_SHARPEN_EXP = "argus_eye_64x96_sharpen_v1_exp"


@dataclass(frozen=True)
class CameraQualityReport:
    """Real-time diagnostic assessment of webcam lighting, resolution, framing & stability."""

    face_visible: bool
    eyes_both_visible: bool
    eye_crop_resolution_px: Tuple[int, int]
    eye_span_px: float
    brightness_mean: float
    contrast_std: float
    sharpness_laplacian: float
    backlighting_detected: bool
    landmark_stability: float
    head_pose_deg: Tuple[float, float, float]
    relative_viewing_distance: str
    inter_ocular_ratio: float
    camera_position_changed: bool
    quality_score: float
    messages: Tuple[str, ...]
    preprocessing_version: str = PREPROCESSING_VERSION_DEFAULT


class CameraQualityAssistant:
    """Tracks camera image health, viewing distance, backlighting, and setup shift."""

    def __init__(
        self,
        *,
        min_eye_span_px: float = 20.0,
        min_brightness: float = 42.0,
        max_brightness: float = 225.0,
        min_contrast_std: float = 18.0,
        min_sharpness: float = 14.0,
        min_inter_ocular_ratio: float = 0.085,
        max_inter_ocular_ratio: float = 0.28,
        max_shift_norm: float = 0.14,
        history_len: int = 12,
    ) -> None:
        self.min_eye_span_px = float(min_eye_span_px)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.min_contrast_std = float(min_contrast_std)
        self.min_sharpness = float(min_sharpness)
        self.min_inter_ocular_ratio = float(min_inter_ocular_ratio)
        self.max_inter_ocular_ratio = float(max_inter_ocular_ratio)
        self.max_shift_norm = float(max_shift_norm)
        self._corner_hist: Deque[np.ndarray] = deque(maxlen=max(3, int(history_len)))
        self._anchor_face_center: Optional[Tuple[float, float]] = None
        self._anchor_io_ratio: Optional[float] = None

    def record_calibration_anchor(self, face_center_norm: Tuple[float, float], inter_ocular_ratio: float) -> None:
        """Anchor baseline face position & scale immediately after a valid calibration."""
        self._anchor_face_center = (float(face_center_norm[0]), float(face_center_norm[1]))
        self._anchor_io_ratio = float(inter_ocular_ratio)

    def reset(self) -> None:
        self._corner_hist.clear()
        self._anchor_face_center = None
        self._anchor_io_ratio = None

    def assess(
        self,
        frame_bgr: Optional[np.ndarray],
        face_result: Optional[Any],
        *,
        preprocessing_version: str = PREPROCESSING_VERSION_DEFAULT,
    ) -> CameraQualityReport:
        """Analyze live webcam frame + landmarks into human-readable actionable guidance."""
        msgs: List[str] = []
        if frame_bgr is None or frame_bgr.size == 0:
            return CameraQualityReport(
                face_visible=False,
                eyes_both_visible=False,
                eye_crop_resolution_px=(0, 0),
                eye_span_px=0.0,
                brightness_mean=0.0,
                contrast_std=0.0,
                sharpness_laplacian=0.0,
                backlighting_detected=False,
                landmark_stability=0.0,
                head_pose_deg=(0.0, 0.0, 0.0),
                relative_viewing_distance="UNKNOWN",
                inter_ocular_ratio=0.0,
                camera_position_changed=False,
                quality_score=0.0,
                messages=("No camera frame available.",),
                preprocessing_version=preprocessing_version,
            )

        fh, fw = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        bg_mean = float(np.mean(small))
        contrast = float(np.std(small))
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())

        geom = getattr(face_result, "eye_geometry", None) if face_result is not None else None
        face_vis = bool(face_result is not None and getattr(face_result, "face_detected", False) and getattr(face_result, "valid", False))
        eyes_vis = bool(
            face_vis
            and geom is not None
            and getattr(geom, "valid", False)
            and not getattr(geom, "partial_occlusion", False)
            and getattr(geom, "left_eye_px", None) is not None
            and getattr(geom, "right_eye_px", None) is not None
        )

        eye_span_px = 0.0
        crop_res = (0, 0)
        io_ratio = 0.0
        face_cx_n, face_cy_n = 0.5, 0.5
        head_pose_deg = (0.0, 0.0, 0.0)
        face_lum = bg_mean
        backlit = False
        stability = 0.0
        cam_shifted = False

        if geom is not None:
            head_pose_deg = (
                round(math.degrees(float(getattr(geom, "head_yaw_rad", 0.0))), 1),
                round(math.degrees(float(getattr(geom, "head_pitch_rad", 0.0))), 1),
                round(math.degrees(float(getattr(geom, "head_roll_rad", 0.0))), 1),
            )
            le = getattr(geom, "left_eye_px", None)
            re = getattr(geom, "right_eye_px", None)
            if le is not None and re is not None and len(le) >= 4 and len(re) >= 4:
                l_span = float(np.linalg.norm(le[0] - le[3]))
                r_span = float(np.linalg.norm(re[0] - re[3]))
                eye_span_px = round(0.5 * (l_span + r_span), 1)
                cw = int(round(1.8 * eye_span_px))
                ch = int(round(cw * (64.0 / 96.0)))
                crop_res = (max(0, cw), max(0, ch))

                l_ctr = 0.5 * (le[0] + le[3])
                r_ctr = 0.5 * (re[0] + re[3])
                io_ratio = float(np.linalg.norm(l_ctr - r_ctr)) / float(max(1, fw))
                face_cx_n = float(0.5 * (l_ctr[0] + r_ctr[0])) / float(max(1, fw))
                face_cy_n = float(0.5 * (l_ctr[1] + r_ctr[1])) / float(max(1, fh))

                # Eye ROI luminance vs outer background border -> detect backlighting cleanly
                x1f = max(0, int(min(l_ctr[0], r_ctr[0]) - eye_span_px))
                x2f = min(fw, int(max(l_ctr[0], r_ctr[0]) + eye_span_px))
                y1f = max(0, int(min(l_ctr[1], r_ctr[1]) - eye_span_px * 0.6))
                y2f = min(fh, int(max(l_ctr[1], r_ctr[1]) + eye_span_px * 0.6))
                if x2f > x1f and y2f > y1f:
                    face_lum = float(np.mean(gray[y1f:y2f, x1f:x2f]))
                    top_band = float(np.mean(gray[: max(10, fh // 6), :]))
                    if top_band > 155.0 and (top_band - face_lum) > 55.0:
                        backlit = True

                # Rolling eye-corner normalized stability across consecutive frames
                corners = np.stack([le[0], le[3], re[0], re[3]]).astype(np.float32)
                corners[:, 0] /= float(max(1, fw))
                corners[:, 1] /= float(max(1, fh))
                self._corner_hist.append(corners)
                if len(self._corner_hist) >= 3:
                    arr = np.stack(list(self._corner_hist), axis=0)
                    jitter = float(np.mean(np.std(arr, axis=0)))
                    stability = round(max(0.0, min(1.0, 1.0 - jitter / 0.015)), 3)
                else:
                    stability = 0.8

        # Actionable feedback messages cleanly prioritized
        if not face_vis:
            msgs.append("Keep your face centered.")
        if face_vis and not eyes_vis:
            msgs.append("Both eyes are not clearly visible.")

        dist_lbl = "UNKNOWN"
        if face_vis and io_ratio > 0.0:
            if io_ratio < self.min_inter_ocular_ratio or (eye_span_px > 0 and eye_span_px < self.min_eye_span_px):
                dist_lbl = "TOO_FAR"
                msgs.append("Move closer.")
            elif io_ratio > self.max_inter_ocular_ratio:
                dist_lbl = "TOO_CLOSE"
                msgs.append("Move slightly farther back.")
            else:
                dist_lbl = "OPTIMAL"

        if face_vis and (face_cx_n < 0.24 or face_cx_n > 0.76 or face_cy_n < 0.18 or face_cy_n > 0.80):
            if "Keep your face centered." not in msgs:
                msgs.append("Keep your face centered.")

        if backlit or face_lum < self.min_brightness or bg_mean < self.min_brightness or contrast < self.min_contrast_std:
            msgs.append("Improve front lighting.")
        if bg_mean > self.max_brightness:
            msgs.append("Reduce direct glare on camera.")

        if face_vis and (abs(head_pose_deg[0]) > 24.0 or abs(head_pose_deg[1]) > 20.0):
            msgs.append("Keep head upright toward screen.")

        if face_vis and self._anchor_face_center is not None and io_ratio > 0.0:
            shift = math.hypot(face_cx_n - self._anchor_face_center[0], face_cy_n - self._anchor_face_center[1])
            scale_diff = abs(io_ratio - float(self._anchor_io_ratio or io_ratio)) / max(io_ratio, 1e-4)
            if shift > self.max_shift_norm or scale_diff > 0.25:
                cam_shifted = True
                msgs.append("Camera position changed. Recalibration required.")

        if not msgs:
            msgs.append("Camera & lighting quality GOOD.")

        # Bounded score 0..1
        score = 0.0
        if face_vis:
            s_eye = 1.0 if eyes_vis else 0.35
            s_lum = 1.0 if (not backlit and self.min_brightness <= face_lum <= self.max_brightness) else 0.5
            s_sharp = min(1.0, sharp / max(self.min_sharpness, 1e-4))
            s_dist = 1.0 if dist_lbl == "OPTIMAL" else 0.6
            score = round(max(0.0, min(1.0, 0.35 * s_eye + 0.25 * s_lum + 0.20 * s_sharp + 0.20 * s_dist)), 3)

        return CameraQualityReport(
            face_visible=face_vis,
            eyes_both_visible=eyes_vis,
            eye_crop_resolution_px=crop_res,
            eye_span_px=eye_span_px,
            brightness_mean=round(face_lum if face_vis else bg_mean, 2),
            contrast_std=round(contrast, 2),
            sharpness_laplacian=round(sharp, 2),
            backlighting_detected=backlit,
            landmark_stability=stability,
            head_pose_deg=head_pose_deg,
            relative_viewing_distance=dist_lbl,
            inter_ocular_ratio=round(io_ratio, 4),
            camera_position_changed=cam_shifted,
            quality_score=score,
            messages=tuple(msgs),
            preprocessing_version=preprocessing_version,
        )


def apply_eye_crop_preprocessing_variant(crop_rgb: np.ndarray, variant: str) -> np.ndarray:
    """Apply experimental preprocessing transform on RGB uint8 eye crops (never alters default unless requested)."""
    v = str(variant).strip().lower()
    if v in ("raw", PREPROCESSING_VERSION_DEFAULT):
        return np.ascontiguousarray(crop_rgb, dtype=np.uint8)
    if v in ("gamma", PREPROCESSING_VERSION_GAMMA_EXP):
        lut = np.array([min(255, int(round(((i / 255.0) ** 0.78) * 255.0))) for i in range(256)], dtype=np.uint8)
        return cv2.LUT(crop_rgb, lut)
    if v in ("clahe", PREPROCESSING_VERSION_CLAHE_EXP):
        lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    if v in ("sharpen", PREPROCESSING_VERSION_SHARPEN_EXP):
        blur = cv2.GaussianBlur(crop_rgb, (3, 3), sigmaX=0.8)
        sharp = cv2.addWeighted(crop_rgb, 1.35, blur, -0.35, 0)
        return np.clip(sharp, 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported eye crop preprocessing variant: {variant!r}")


def evaluate_preprocessing_variants_on_crops(
    left_crops_rgb: np.ndarray,
    right_crops_rgb: np.ndarray,
    face_geom: np.ndarray,
    yaw_pitch_gt: np.ndarray,
    gaze_engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compare raw vs gamma/CLAHE/sharpen preprocessing numerically & experimentally on paired crops."""
    variants = (
        PREPROCESSING_VERSION_DEFAULT,
        PREPROCESSING_VERSION_GAMMA_EXP,
        PREPROCESSING_VERSION_CLAHE_EXP,
        PREPROCESSING_VERSION_SHARPEN_EXP,
    )
    results: Dict[str, Any] = {}
    n = min(len(left_crops_rgb), len(right_crops_rgb), len(yaw_pitch_gt))
    for var in variants:
        l_stats_b, l_stats_c, l_stats_s = [], [], []
        yaw_errs, pitch_errs = [], []
        for i in range(n):
            le = apply_eye_crop_preprocessing_variant(left_crops_rgb[i], var)
            re = apply_eye_crop_preprocessing_variant(right_crops_rgb[i], var)
            gray = cv2.cvtColor(le, cv2.COLOR_RGB2GRAY)
            l_stats_b.append(float(np.mean(gray)))
            l_stats_c.append(float(np.std(gray)))
            l_stats_s.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if gaze_engine is not None and getattr(gaze_engine, "_ort_session", None) is not None:
                from src.gaze.datasets import preprocess_eye_crop

                le_t = preprocess_eye_crop(le, is_bgr=False)[None, ...]
                re_t = preprocess_eye_crop(re, is_bgr=False)[None, ...]
                fg_t = np.asarray(face_geom[i], dtype=np.float32)[None, ...]
                geom_k = getattr(gaze_engine, "_ort_geom_name", "face_geom")
                out_k = getattr(gaze_engine, "_ort_out_name", "yaw_pitch_rad")
                yp = gaze_engine._ort_session.run([out_k], {"left_eye": le_t, "right_eye": re_t, geom_k: fg_t})[0][0]
                yaw_errs.append(abs(math.degrees(float(yp[0]) - float(yaw_pitch_gt[i, 0]))))
                pitch_errs.append(abs(math.degrees(float(yp[1]) - float(yaw_pitch_gt[i, 1]))))

        entry: Dict[str, Any] = {
            "sample_count": n,
            "mean_brightness": round(float(np.mean(l_stats_b)), 2) if l_stats_b else 0.0,
            "mean_contrast_std": round(float(np.mean(l_stats_c)), 2) if l_stats_c else 0.0,
            "mean_sharpness_var": round(float(np.mean(l_stats_s)), 2) if l_stats_s else 0.0,
        }
        if yaw_errs:
            entry["yaw_mae_deg"] = round(float(np.mean(yaw_errs)), 4)
            entry["pitch_mae_deg"] = round(float(np.mean(pitch_errs)), 4)
        results[var] = entry

    raw_p = results.get(PREPROCESSING_VERSION_DEFAULT, {}).get("pitch_mae_deg")
    recommended = PREPROCESSING_VERSION_DEFAULT
    if raw_p is not None:
        best_v = min(
            (v for v in variants if "pitch_mae_deg" in results[v]),
            key=lambda v: results[v]["pitch_mae_deg"],
        )
        # Only adopt modified preprocessing over trained raw distribution if Pitch MAE meaningfully improves (>0.15 deg)
        if results[best_v]["pitch_mae_deg"] + 0.15 < raw_p:
            recommended = best_v
    return {
        "variants": results,
        "recommended_default_preprocessing": recommended,
        "policy": "Pretrained DS-CNN/MobileNetV3 remain on trained raw normalization unless task validation proves improvement.",
    }


def benchmark_camera_resolution_modes(
    modes: Tuple[Tuple[int, int], ...] = ((640, 480), (1280, 720)),
    *,
    camera_index: int = 0,
    num_frames: int = 8,
    capture_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compare supported OpenCVCamera resolution modes safely without hanging if hardware missing."""
    from src.camera.opencv_camera import OpenCVCamera

    out: Dict[str, Any] = {}
    for w, h in modes:
        cam = OpenCVCamera(
            camera_index=camera_index,
            width=w,
            height=h,
            target_fps=30,
            fourcc="MJPG",
            capture_factory=capture_factory,
        )
        opened = cam.open()
        valid_frames = 0
        latencies: List[float] = []
        actual_shape: Optional[Tuple[int, int]] = None
        sharp_vals: List[float] = []
        if opened:
            try:
                for _ in range(max(1, int(num_frames))):
                    t0 = time.perf_counter()
                    fr = cam.read()
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    if fr.is_valid and fr.data is not None:
                        valid_frames += 1
                        actual_shape = (int(fr.width), int(fr.height))
                        gray = cv2.cvtColor(fr.data, cv2.COLOR_BGR2GRAY)
                        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
                        sharp_vals.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
            finally:
                cam.release()
        out[f"{w}x{h}"] = {
            "requested": [w, h],
            "opened": opened,
            "actual_resolution": list(actual_shape) if actual_shape else None,
            "valid_frames": valid_frames,
            "mean_read_ms": round(float(np.mean(latencies)), 2) if latencies else None,
            "mean_sharpness": round(float(np.mean(sharp_vals)), 2) if sharp_vals else None,
        }
    return out
