"""Run P13-G temporal cursor filtering & UI boundary-hysteresis benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.temporal import benchmark_temporal_gaze_filters
from src.iot.patient_ui import PatientCommunicationController


def _benchmark_boundary_hysteresis() -> Dict[str, Any]:
    """Compare edge-jitter dwell stability with hysteresis_margin=0.0 vs 0.025 on focus4 Water border."""
    rng = np.random.default_rng(77)
    probe = PatientCommunicationController(layout_mode="focus4", dwell_seconds=1.2)
    water = next(b for b in probe.buttons if b.label == "Water")
    # Oscillate across top edge (water.y1 +/- 0.008) where jitter drops into outer top bezel margin cleanly
    xs = np.full(60, 0.5 * (water.x1 + water.x2))
    ys = water.y1 + np.clip(rng.normal(0.0, 0.007, size=60), -0.012, 0.012)

    results: Dict[str, Any] = {}
    for label, margin in (("no_hysteresis_0.0", 0.0), ("with_hysteresis_0.025", 0.025)):
        ctrl = PatientCommunicationController(layout_mode="focus4", dwell_seconds=1.2)
        ctrl.hysteresis_margin_norm = margin
        resets = 0
        confirmed_step1 = False
        prev_hovered = None
        for x, y in zip(xs, ys):
            ctrl.step_cursor((float(x), float(y)), tracking_state="ACTIVE", dt_s=0.04, confidence=0.90)
            if prev_hovered == "Water" and ctrl.hovered_label is None and ctrl.pending_confirmation is None:
                resets += 1
            if ctrl.pending_confirmation == "Water":
                confirmed_step1 = True
            prev_hovered = ctrl.hovered_label
        results[label] = {
            "hysteresis_margin_norm": margin,
            "chatter_hover_resets": resets,
            "reached_step1_confirm": confirmed_step1,
        }
    return results


def main() -> int:
    bench = benchmark_temporal_gaze_filters(fps=25.0, noise_std_norm=0.018, seed=42)
    bench["report_id"] = "P13_CURSOR_FILTER_BENCHMARK"
    bench["boundary_hysteresis_eval"] = _benchmark_boundary_hysteresis()
    bench["notes"] = (
        "Synthetic deterministic benchmark combining stationary fixation, short blink (0.2s), "
        "low-confidence burst (0.15s @ conf=0.22), horizontal saccade, vertical saccade, and sustained tracking loss."
    )
    out_path = Path("reports/P13_CURSOR_FILTER_BENCHMARK.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
