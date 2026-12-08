"""ARGUS Motion V4 (Experimental): Hybrid Hand V2 + Geometric + Palm Orientation + Temporal Guard.

Does NOT overwrite or auto-promote over preserved Hand V2 (models/hand_v2/hand_mlp_v2_selected.pt).
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.control.commands import WheelchairCommand
from src.hand.base import HandGestureLabel, HandPrediction
from src.hand.mediapipe_landmarker import HandLandmarkResult
from src.hand.classifier import HandClassifierConfig, HandGestureClassifier
from src.hand.geometric_baseline import classify_hand_geometric_directional
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH

_MOVEMENT_MAP: Dict[HandGestureLabel, WheelchairCommand] = {
    HandGestureLabel.POINT_UP: WheelchairCommand.FORWARD,
    HandGestureLabel.POINT_DOWN: WheelchairCommand.BACKWARD,
    HandGestureLabel.POINT_LEFT: WheelchairCommand.LEFT,
    HandGestureLabel.POINT_RIGHT: WheelchairCommand.RIGHT,
    HandGestureLabel.OPEN_PALM: WheelchairCommand.STOP,
    HandGestureLabel.CLOSED_FIST: WheelchairCommand.STOP,
    HandGestureLabel.OTHER_HAND: WheelchairCommand.STOP,
    HandGestureLabel.UNKNOWN: WheelchairCommand.STOP,
    HandGestureLabel.NO_HAND: WheelchairCommand.STOP,
}


@dataclass(frozen=True)
class MotionV4Decision:
    """Detailed hybrid Motion V4 classification + safety output."""

    gesture: HandGestureLabel
    command: WheelchairCommand
    confidence: float
    emergency_stop: bool
    reason: str
    v2_label: str
    v2_confidence: float
    geometric_label: str
    palm_facing_score: float
    ood_rejected: bool
    stale_rejected: bool


def mirror_correct_landmarks(
    landmarks: np.ndarray,
    *,
    handedness: Optional[str],
    camera_mirrored: bool,
) -> Tuple[np.ndarray, Optional[str]]:
    """Canonicalize horizontally mirrored webcam landmarks back into unmirrored optical space."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if not camera_mirrored:
        return pts, handedness
    corrected = pts.copy()
    corrected[:, 0] = 1.0 - corrected[:, 0]
    swapped = (
        "Left" if handedness == "Right" else ("Right" if handedness == "Left" else handedness)
    )
    return corrected, swapped


def compute_palm_orientation_and_ood(landmarks: np.ndarray) -> Tuple[float, float, bool, str]:
    """Compute palm normal Z-alignment score, image palm span & OOD bounds check."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return 0.0, 0.0, True, "invalid_shape_or_nonfinite"
    palm_span = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
    if palm_span < 0.035 or palm_span > 0.70:
        return 0.0, palm_span, True, f"ood_palm_span:{palm_span:.3f}"

    v1 = pts[5] - pts[0]
    v2 = pts[17] - pts[0]
    normal = np.cross(v1, v2)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-5:
        return 0.0, palm_span, True, "degenerate_palm_plane"
    palm_facing_score = abs(float(normal[2]) / norm)
    return palm_facing_score, palm_span, False, "ok"


class TinyHandTemporalTCN(nn.Module):
    """Experimental Pi-ready 1D temporal CNN over (B, T, 63) normalized hand sequences."""

    def __init__(self, in_dim: int = 63, channels: int = 48, num_classes: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, num_classes),
        )

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        return self.net(seq_x.transpose(1, 2))


@dataclass(frozen=True)
class HandSequenceSample:
    """Single genuinely ordered hand gesture sequence frame (numerical only)."""

    participant_id: str
    session_id: str
    seq_idx: int
    timestamp_s: float
    gesture_label: str
    handedness: str
    landmarks_21x3: List[List[float]]


class HandSequenceCollector:
    """Records strictly ordered landmark streams for future temporal TCN/GRU training."""

    def __init__(self, out_dir: Path = Path("data/hand_sequences"), participant_id: str = "p001") -> None:
        self.out_dir = Path(out_dir)
        self.participant_id = participant_id
        self.session_id = time.strftime("%Y%m%d_%H%M%S")
        self.frames: List[HandSequenceSample] = []

    def add_frame(
        self,
        *,
        timestamp_s: float,
        gesture_label: str,
        landmarks: np.ndarray,
        handedness: str = "Unknown",
    ) -> bool:
        if self.frames and timestamp_s <= self.frames[-1].timestamp_s:
            return False
        pts = np.asarray(landmarks, dtype=np.float32)
        if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
            return False
        self.frames.append(
            HandSequenceSample(
                participant_id=self.participant_id,
                session_id=self.session_id,
                seq_idx=len(self.frames),
                timestamp_s=float(timestamp_s),
                gesture_label=str(gesture_label),
                handedness=str(handedness),
                landmarks_21x3=[[round(float(v), 5) for v in row] for row in pts],
            )
        )
        return True

    def save_jsonl(self) -> Optional[Path]:
        if not self.frames:
            return None
        dest = self.out_dir / self.participant_id / f"{self.session_id}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(json.dumps(asdict(f)) for f in self.frames) + "\n", encoding="utf-8")
        return dest


class ARGUSMotionV4Hybrid:
    """Experimental hybrid hand recognizer: V2 104D MLP + Geometric + OOD + Hysteresis + STOP Priority."""

    def __init__(
        self,
        *,
        v2_checkpoint: Path = DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
        min_v2_confidence: float = 0.72,
        move_hysteresis_frames: int = 3,
        hold_duration_s: float = 0.0,
        max_frame_age_s: float = 0.40,
        move_auth_ttl_s: float = 4.0,
        camera_mirrored: bool = False,
    ) -> None:
        self.classifier = HandGestureClassifier(
            HandClassifierConfig(
                checkpoint_path=v2_checkpoint,
                min_confidence=min_v2_confidence,
                min_margin=0.14,
                stability_window=1,  # Motion V4 manages asymmetric STOP-priority hysteresis itself
                stability_required=1,
            )
        )
        self.move_hysteresis_frames = max(1, int(move_hysteresis_frames))
        self.hold_duration_s = max(0.0, float(hold_duration_s))
        self.max_frame_age_s = float(max_frame_age_s)
        self.move_auth_ttl_s = float(move_auth_ttl_s)
        self.camera_mirrored = bool(camera_mirrored)
        self._streak_label: Optional[HandGestureLabel] = None
        self._streak_count: int = 0
        self._move_started_s: Optional[float] = None
        self._estop_latched: bool = False

    def initialize(self) -> bool:
        return self.classifier.initialize()

    def reset(self) -> None:
        self._streak_label = None
        self._streak_count = 0
        self._move_started_s = None
        self._estop_latched = False
        self.classifier.reset_temporal_state()

    def reset_estop(self) -> None:
        self._estop_latched = False
        self._streak_label = None
        self._streak_count = 0

    def step(
        self,
        landmark_result: Optional[HandLandmarkResult],
        *,
        image_width: int = 640,
        image_height: int = 480,
        frame_timestamp_s: Optional[float] = None,
        now_s: Optional[float] = None,
        armed: bool = True,
        mode_is_mobility: bool = True,
        safety_locked: bool = False,
        require_geo_agreement_for_movement: bool = True,
    ) -> MotionV4Decision:
        ts = time.monotonic() if now_s is None else float(now_s)
        if safety_locked or not mode_is_mobility:
            self._streak_label = None
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN,
                WheelchairCommand.STOP,
                0.0,
                self._estop_latched,
                "safety_locked_stop" if safety_locked else "non_mobility_mode_stop",
                "UNKNOWN",
                0.0,
                "UNKNOWN",
                0.0,
                False,
                False,
            )
        if frame_timestamp_s is not None and (ts - float(frame_timestamp_s)) > self.max_frame_age_s:
            self._streak_label = None
            self._streak_count = 0
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, 0.0, self._estop_latched,
                "stale_frame_stop", "UNKNOWN", 0.0, "UNKNOWN", 0.0, False, True
            )

        if landmark_result is None or not landmark_result.valid or not landmark_result.hand_detected or landmark_result.landmarks is None:
            self._streak_label = None
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.NO_HAND, WheelchairCommand.STOP, 0.0, self._estop_latched,
                "no_hand_stop", "NO_HAND", 0.0, "NO_HAND", 0.0, False, False
            )

        if getattr(landmark_result, "hand_count", 1) > 1:
            self._streak_label = None
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, 0.0, self._estop_latched,
                "multi_hand_ambiguity_stop", "UNKNOWN", 0.0, "UNKNOWN", 0.0, False, False
            )

        pts, handed = mirror_correct_landmarks(
            landmark_result.landmarks,
            handedness=landmark_result.handedness,
            camera_mirrored=self.camera_mirrored,
        )
        palm_score, _, ood_flag, ood_reason = compute_palm_orientation_and_ood(pts)
        if ood_flag:
            self._streak_label = None
            self._streak_count = 0
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, 0.0, self._estop_latched,
                ood_reason, "UNKNOWN", 0.0, "UNKNOWN", palm_score, True, False
            )

        norm_lm = HandLandmarkResult(
            hand_detected=True,
            valid=True,
            landmarks=pts,
            normalized_features=None,
            handedness=handed,
            handedness_score=landmark_result.handedness_score,
            timestamp_ms=landmark_result.timestamp_ms,
            inference_latency_ms=landmark_result.inference_latency_ms,
        )
        v2_out = self.classifier.classify(norm_lm, image_width=image_width, image_height=image_height, now_s=ts)
        v2_conf = float(v2_out.top3_probabilities[0][1]) if v2_out.top3_probabilities else 0.0
        v2_raw = v2_out.raw_label
        geo = classify_hand_geometric_directional(pts, image_width=image_width, image_height=image_height)

        # 1. Immediate zero-delay STOP / E-STOP priority from either V2 or confident geometric stop
        if (v2_out.rejected_reason is None and v2_raw == HandGestureLabel.CLOSED_FIST) or (
            geo.label == HandGestureLabel.CLOSED_FIST and geo.confidence >= 0.85 and v2_raw == HandGestureLabel.CLOSED_FIST
        ):
            self._estop_latched = True
            self._streak_label = HandGestureLabel.CLOSED_FIST
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.CLOSED_FIST, WheelchairCommand.STOP, max(v2_conf, geo.confidence),
                True, "estop_closed_fist_priority", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        if self._estop_latched:
            return MotionV4Decision(
                v2_raw, WheelchairCommand.STOP, v2_conf, True,
                "estop_latched_requires_reset", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        if (v2_out.rejected_reason is None and v2_raw == HandGestureLabel.OPEN_PALM) or (
            geo.label == HandGestureLabel.OPEN_PALM and geo.confidence >= 0.85
        ):
            self._streak_label = HandGestureLabel.OPEN_PALM
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.OPEN_PALM, WheelchairCommand.STOP, max(v2_conf, geo.confidence),
                False, "immediate_stop_open_palm", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        # 2. Movement proposals: require V2 acceptance + optional geometric safety agreement + hysteresis + TTL
        proposed_cmd = _MOVEMENT_MAP.get(v2_raw, WheelchairCommand.STOP)
        if v2_out.rejected_reason is not None or proposed_cmd == WheelchairCommand.STOP:
            self._streak_label = None
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.OTHER_HAND if v2_raw == HandGestureLabel.OTHER_HAND else HandGestureLabel.UNKNOWN,
                WheelchairCommand.STOP,
                v2_conf,
                False,
                v2_out.rejected_reason or "non_movement_pose",
                v2_raw.value,
                v2_conf,
                geo.label.value,
                palm_score,
                False,
                False,
            )

        # Strict disagreement filter: block movement if geometric clearly thinks STOP or another pointing direction
        if require_geo_agreement_for_movement and geo.label != v2_raw:
            self._streak_label = None
            self._streak_count = 0
            self._move_started_s = None
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, v2_conf, False,
                f"hybrid_disagreement_stop(v2={v2_raw.value},geo={geo.label.value})",
                v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        if not armed:
            return MotionV4Decision(
                v2_raw, WheelchairCommand.STOP, v2_conf, False,
                "disarmed_stop", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        # Hysteresis confirmation + continuous TTL timeout
        if self._streak_label == v2_raw:
            self._streak_count += 1
        else:
            self._streak_label = v2_raw
            self._streak_count = 1
            self._move_started_s = ts

        if self._streak_count < self.move_hysteresis_frames:
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, v2_conf, False,
                f"hysteresis:{self._streak_count}/{self.move_hysteresis_frames}",
                v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        held_s = (ts - self._move_started_s) if self._move_started_s is not None else 0.0
        if self.hold_duration_s > 0.0 and held_s < self.hold_duration_s:
            return MotionV4Decision(
                HandGestureLabel.UNKNOWN, WheelchairCommand.STOP, v2_conf, False,
                f"hold_duration:{held_s:.2f}s<{self.hold_duration_s:.2f}s",
                v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        if self._move_started_s is not None and held_s > self.move_auth_ttl_s:
            return MotionV4Decision(
                v2_raw, WheelchairCommand.STOP, v2_conf, False,
                "movement_auth_timeout_stop", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
            )

        return MotionV4Decision(
            v2_raw, proposed_cmd, v2_conf, False,
            "hybrid_v4_accepted", v2_raw.value, v2_conf, geo.label.value, palm_score, False, False
        )
