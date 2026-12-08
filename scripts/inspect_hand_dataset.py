"""Read-only inspector for genuine collected hand landmark sessions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import (
    DEFAULT_RAW_DATA_DIR,
    TRAINABLE_GESTURE_CLASSES,
    load_raw_sessions,
)


def inspect_dataset(
    raw_dir: Path = DEFAULT_RAW_DATA_DIR,
    *,
    target_per_class_per_session: int = 100,
) -> Dict[str, Any]:
    """Inspect raw genuine hand landmark sessions without modifying any files."""
    records, diag = load_raw_sessions(raw_dir)
    session_files = sorted(Path(raw_dir).glob("*/*/samples.jsonl")) if Path(raw_dir).exists() else []

    per_session: Dict[str, Any] = {}
    for sfile in session_files:
        sid = sfile.parent.name
        pid = sfile.parent.parent.name
        raw_lines = [ln for ln in sfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
        s_recs = [r for r in records if r.participant_id == pid and r.session_id == sid]
        cls_counts = Counter(r.gesture_label for r in s_recs)
        hand_counts = Counter(r.handedness for r in s_recs)
        missing = [c for c in TRAINABLE_GESTURE_CLASSES if cls_counts[c] == 0]
        incomplete = [
            c for c in TRAINABLE_GESTURE_CLASSES if cls_counts[c] < target_per_class_per_session
        ]
        complete = len(incomplete) == 0 and len(s_recs) > 0
        per_session[f"{pid}/{sid}"] = {
            "participant_id": pid,
            "session_id": sid,
            "total_lines": len(raw_lines),
            "valid_samples": len(s_recs),
            "class_counts": {c: int(cls_counts[c]) for c in TRAINABLE_GESTURE_CLASSES},
            "handedness_counts": dict(hand_counts),
            "missing_classes": missing,
            "incomplete_classes": incomplete,
            "complete": complete,
            "safely_resumable": not complete,
        }

    n_sessions = diag["session_count"]
    pilot_needed = max(0, 3 - n_sessions)
    full_needed = max(0, 6 - n_sessions)

    return {
        "raw_dir": str(raw_dir),
        "total_recorded_lines": sum(v["total_lines"] for v in per_session.values()),
        "valid_samples": diag["accepted_samples"],
        "invalid_or_rejected_samples": diag["rejected_samples"],
        "exact_duplicates_dropped": diag["exact_duplicates_dropped"],
        "near_duplicates_flagged": diag["near_duplicates_flagged"],
        "overall_class_counts": {
            c: int(diag["class_distribution"].get(c, 0)) for c in TRAINABLE_GESTURE_CLASSES
        },
        "overall_handedness_counts": diag["handedness_distribution"],
        "missing_classes_overall": [
            c for c in TRAINABLE_GESTURE_CLASSES if diag["class_distribution"].get(c, 0) == 0
        ],
        "participant_count": diag["participant_count"],
        "session_count": n_sessions,
        "additional_sessions_for_3_session_pilot": pilot_needed,
        "additional_sessions_for_6_session_recommended": full_needed,
        "sessions": per_session,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect genuine hand landmark dataset (read-only)")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--target-per-class", type=int, default=100)
    args = parser.parse_args()

    summary = inspect_dataset(args.raw_dir, target_per_class_per_session=args.target_per_class)
    print(json.dumps(summary, indent=2))

    n_sess = summary["session_count"]
    if summary["additional_sessions_for_3_session_pilot"] > 0:
        next_idx = n_sess + 1
        print(
            f"\n[NEXT] Collect {summary['additional_sessions_for_3_session_pilot']} more session(s) "
            f"for 3-session pilot (or {summary['additional_sessions_for_6_session_recommended']} for 6-session dataset):"
        )
        print(
            f"  python scripts/collect_hand_dataset.py --participant-id p001 "
            f"--session-id {time.strftime('%Y%m%d')}_s{next_idx:02d}"
        )
    else:
        print("\n[READY] Minimum 3-session pilot satisfied. Run: python scripts/prepare_hand_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
