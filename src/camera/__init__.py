"""Camera input interfaces, frame data models, OpenCV capture, and display utilities."""

from .base import CameraFrame, CameraSource, CameraStatus
from .display import (
    DEFAULT_PREVIEW_HEIGHT,
    DEFAULT_PREVIEW_WIDTH,
    DisplayViewportTransform,
    compute_display_size,
    create_resizable_window,
    draw_hud_panels,
    is_exit_key,
    query_active_window_size,
    resize_preserving_aspect,
)
from .opencv_camera import OpenCVCamera
from .quality_assistant import (
    PREPROCESSING_VERSION_CLAHE_EXP,
    PREPROCESSING_VERSION_DEFAULT,
    PREPROCESSING_VERSION_GAMMA_EXP,
    PREPROCESSING_VERSION_SHARPEN_EXP,
    CameraQualityAssistant,
    CameraQualityReport,
    apply_eye_crop_preprocessing_variant,
    benchmark_camera_resolution_modes,
    evaluate_preprocessing_variants_on_crops,
)

__all__ = [
    "CameraFrame",
    "CameraQualityAssistant",
    "CameraQualityReport",
    "CameraSource",
    "CameraStatus",
    "DEFAULT_PREVIEW_HEIGHT",
    "DEFAULT_PREVIEW_WIDTH",
    "DisplayViewportTransform",
    "OpenCVCamera",
    "PREPROCESSING_VERSION_CLAHE_EXP",
    "PREPROCESSING_VERSION_DEFAULT",
    "PREPROCESSING_VERSION_GAMMA_EXP",
    "PREPROCESSING_VERSION_SHARPEN_EXP",
    "apply_eye_crop_preprocessing_variant",
    "benchmark_camera_resolution_modes",
    "compute_display_size",
    "create_resizable_window",
    "draw_hud_panels",
    "evaluate_preprocessing_variants_on_crops",
    "is_exit_key",
    "query_active_window_size",
    "resize_preserving_aspect",
]