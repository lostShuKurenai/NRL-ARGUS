"""Unit tests for P13-G Advanced Temporal Filtering, Vertical Lag & Boundary Hysteresis."""

from __future__ import annotations

import unittest

from src.gaze.temporal import ConfidenceAdaptiveGazeFilter, benchmark_temporal_gaze_filters
from src.iot.patient_ui import PatientCommunicationController


class TestP13Milestone4Temporal(unittest.TestCase):
    def test_confidence_adaptive_filter_blocks_low_conf_and_preserves_vertical_speed(self) -> None:
        flt = ConfidenceAdaptiveGazeFilter(min_confidence=0.40, blink_hold_max_s=0.45)
        pos0, st0 = flt.update((0.50, 0.20), face_detected=True, eyes_open=True, now_s=0.0, confidence=0.92)
        self.assertEqual(st0, "ACTIVE")
        self.assertEqual(pos0, (0.50, 0.20))

        # Low-confidence spike pauses instead of jumping cursor
        pos1, st1 = flt.update((0.95, 0.95), face_detected=True, eyes_open=True, now_s=0.10, confidence=0.20)
        self.assertEqual(st1, "BLINK_HOLD")
        self.assertEqual(pos1, (0.50, 0.20))

        # Sustained low confidence triggers TRACKING_LOST cleanly
        pos2, st2 = flt.update((0.95, 0.95), face_detected=True, eyes_open=True, now_s=0.60, confidence=0.20)
        self.assertEqual(st2, "TRACKING_LOST")
        self.assertIsNone(pos2)

        # Fresh vertical saccade recovery converges rapidly
        flt.update((0.50, 0.20), face_detected=True, eyes_open=True, now_s=1.0, confidence=0.95)
        pos_v, st_v = flt.update((0.50, 0.80), face_detected=True, eyes_open=True, now_s=1.04, confidence=0.95)
        self.assertEqual(st_v, "ACTIVE")
        assert pos_v is not None
        self.assertGreater(pos_v[1], 0.50)

    def test_temporal_benchmark_covers_five_filters_and_vertical_latency(self) -> None:
        res = benchmark_temporal_gaze_filters(fps=25.0)
        for key in ("adaptive_ema", "one_euro", "kalman_2d", "confidence_adaptive", "velocity_fixation"):
            self.assertIn(key, res["filters"])
            m = res["filters"][key]
            self.assertEqual(m["lost_tracking_leaks"], 0)
            self.assertIsNotNone(m["horizontal_response_delay_ms"])
            self.assertIsNotNone(m["vertical_response_delay_ms"])
            self.assertGreater(m["jitter_reduction_pct"], 25.0)
        # Confidence adaptive / velocity fixation suppress the 0.15s low-confidence spike
        self.assertLess(res["filters"]["confidence_adaptive"]["low_conf_burst_drift_norm"], 0.05)

    def test_ui_hysteresis_low_confidence_guard_and_rearm_cooldown(self) -> None:
        ctrl = PatientCommunicationController(layout_mode="focus4", dwell_seconds=1.0)
        water = next(b for b in ctrl.buttons if b.label == "Water")

        # Enter Water button cleanly
        ctrl.step_cursor((water.x1 + 0.05, water.y1 + 0.05), tracking_state="ACTIVE", dt_s=0.05, confidence=0.90)
        self.assertEqual(ctrl.hovered_label, "Water")

        # Jitter into the inter-tile dead gap within hysteresis margin keeps dwell alive without resetting!
        food = next(b for b in ctrl.buttons if b.label == "Food")
        gap_x = 0.5 * (water.x2 + food.x1)
        ctrl.step_cursor((gap_x, water.y1 + 0.05), tracking_state="ACTIVE", dt_s=0.40, confidence=0.90)
        self.assertEqual(ctrl.hovered_label, "Water")
        self.assertAlmostEqual(ctrl.dwell_elapsed_s, 0.40, places=3)

        # Low confidence blocks dwell progression
        ctrl.step_cursor((water.x1 + 0.05, water.y1 + 0.05), tracking_state="ACTIVE", dt_s=0.90, confidence=0.20)
        self.assertAlmostEqual(ctrl.dwell_elapsed_s, 0.40, places=3)
        self.assertIsNone(ctrl.pending_confirmation)

        # Tracking loss cancels dwell immediately
        ctrl.step_cursor(None, tracking_state="TRACKING_LOST", dt_s=0.04, confidence=0.0)
        self.assertIsNone(ctrl.hovered_label)
        self.assertEqual(ctrl.dwell_elapsed_s, 0.0)

        # Complete confirm -> post-submission rearm cooldown prevents immediate double trigger on a tiny dt step
        ctrl.step_cursor((0.20, 0.25), tracking_state="ACTIVE", dt_s=0.05, confidence=0.95)
        ctrl.step_cursor((0.20, 0.25), tracking_state="ACTIVE", dt_s=1.05, confidence=0.95)
        self.assertEqual(ctrl.pending_confirmation, "Water")
        confirm_btn = next(b for b in ctrl.buttons if b.request_type == "__CONFIRM_PENDING__")
        cx, cy = (confirm_btn.x1 + confirm_btn.x2) * 0.5, (confirm_btn.y1 + confirm_btn.y2) * 0.5
        ctrl.step_cursor((cx, cy), tracking_state="ACTIVE", dt_s=0.05, confidence=0.95)
        ctrl.step_cursor((cx, cy), tracking_state="ACTIVE", dt_s=1.05, confidence=0.95)
        self.assertIsNone(ctrl.pending_confirmation)
        self.assertGreater(ctrl._rearm_cooldown_remaining_s, 0.0)


if __name__ == "__main__":
    unittest.main()
