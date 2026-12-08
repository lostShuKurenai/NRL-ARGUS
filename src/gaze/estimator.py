"""Calibrated geometric gaze estimator with head-orientation compensation."""

import math
from typing import Optional

from src.camera.base import CameraFrame
from src.eye.base import EyeState
from src.eye.features import EyeGeometryFeatures
from src.eye.mediapipe_face_landmarker import FaceLandmarkResult
from src.gaze.base import GazeDirection, GazeEstimate, GazeEstimator
from src.gaze.calibration import GazeCalibrationProfile


class GeometricGazeEstimator(GazeEstimator):
    """Estimates discrete gaze direction from iris position + head pose compensation."""

    def __init__(self, profile: Optional[GazeCalibrationProfile] = None) -> None:
        self.profile = profile or GazeCalibrationProfile()

    def set_profile(self, profile: GazeCalibrationProfile) -> None:
        self.profile = profile

    def estimate_from_geometry(
        self,
        geom: Optional[EyeGeometryFeatures],
        *,
        eye_state: EyeState = EyeState.OPEN,
        timestamp_s: float = 0.0,
    ) -> GazeEstimate:
        """Compute user-relative GazeDirection from bilateral eye/iris geometry."""
        if (
            geom is None
            or not geom.valid
            or eye_state != EyeState.OPEN
            or geom.iris_rel_x is None
            or geom.iris_rel_y is None
            or not (math.isfinite(geom.iris_rel_x) and math.isfinite(geom.iris_rel_y))
        ):
            return GazeEstimate(
                direction=GazeDirection.UNKNOWN,
                confidence=0.0,
                timestamp_s=timestamp_s,
                rel_x=None,
                rel_y=None,
                valid=False,
            )

        # Compensate iris ratios for head yaw/pitch so head drift does not masquerade as eye gaze.
        comp_x = float(geom.iris_rel_x) + self.profile.head_yaw_gain * math.sin(geom.head_yaw_rad)
        comp_y = float(geom.iris_rel_y) + self.profile.head_pitch_gain * math.sin(geom.head_pitch_rad)

        # Unmirrored camera: user's physical RIGHT shifts iris to smaller image X;
        # user's physical LEFT shifts iris to larger image X.
        if comp_x < self.profile.img_left_threshold_x:
            direction = GazeDirection.RIGHT
        elif comp_x > self.profile.img_right_threshold_x:
            direction = GazeDirection.LEFT
        elif comp_y < self.profile.up_threshold_y:
            direction = GazeDirection.UP
        elif comp_y > self.profile.down_threshold_y:
            direction = GazeDirection.DOWN
        else:
            direction = GazeDirection.CENTER

        conf = float(geom.confidence) if self.profile.is_calibrated else min(0.60, float(geom.confidence))
        return GazeEstimate(
            direction=direction,
            confidence=conf,
            timestamp_s=timestamp_s,
            rel_x=comp_x,
            rel_y=comp_y,
            valid=True,
        )

    def estimate_from_face_result(
        self,
        face_result: Optional[FaceLandmarkResult],
        *,
        eye_state: EyeState = EyeState.OPEN,
        timestamp_s: float = 0.0,
    ) -> GazeEstimate:
        if face_result is None or not face_result.valid or not face_result.face_detected:
            return self.estimate_from_geometry(None, eye_state=EyeState.UNKNOWN, timestamp_s=timestamp_s)
        return self.estimate_from_geometry(
            face_result.eye_geometry,
            eye_state=eye_state,
            timestamp_s=timestamp_s,
        )

    def estimate(self, frame: CameraFrame) -> Optional[GazeEstimate]:
        """Use estimate_from_face_result in shared single-camera pipelines."""
        return None
