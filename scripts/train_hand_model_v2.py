"""V2 hand gesture dataset prep, session-CV candidate selection, and reserved test evaluation."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import (
    DEFAULT_RAW_DATA_DIR,
    DEFAULT_V2_PROCESSED_DATA_DIR,
    export_prepared_dataset,
    load_raw_sessions,
)
from src.hand.geometry_features import SCHEMA_V2_GEOM_84D, SCHEMA_V3_FLEX_GEOM_104D
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.hand.training import compare_v2_candidates_with_session_cv, evaluate_checkpoint

DEFAULT_V2_MODELS_DIR = Path("models/hand_v2")
DEFAULT_V2_FINAL_REPORT_PATH = Path("reports/hand_v2_final_evaluation.json")
RESERVED_TEST_SESSION = "20261206_s06"
DEFAULT_VAL_SESSION = "20261206_s05"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRL_ARGUS V2 hand model training & selection")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_V2_PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_V2_MODELS_DIR)
    parser.add_argument("--reserved-test-session", default=RESERVED_TEST_SESSION)
    parser.add_argument("--val-session", default=DEFAULT_VAL_SESSION)
    parser.add_argument("--evaluate-reserved-test", action="store_true")
    parser.add_argument("--final-report", type=Path, default=DEFAULT_V2_FINAL_REPORT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records, _ = load_raw_sessions(args.raw_dir)
    sessions = sorted({r.session_id for r in records})
    if args.reserved_test_session not in sessions:
        print(
            f"[ERROR] Reserved test session {args.reserved_test_session!r} not found in {sessions}",
            file=sys.stderr,
        )
        return 1
    if args.val_session not in sessions or args.val_session == args.reserved_test_session:
        print(
            f"[ERROR] Invalid val session {args.val_session!r} for sessions={sessions}",
            file=sys.stderr,
        )
        return 1

    train_sessions = [
        s for s in sessions if s not in (args.reserved_test_session, args.val_session)
    ]
    if not train_sessions:
        print("[ERROR] Need at least 1 training session", file=sys.stderr)
        return 1

    manifest = export_prepared_dataset(
        raw_root=args.raw_dir,
        output_dir=args.processed_dir,
        schema_versions=(SCHEMA_V2_GEOM_84D, SCHEMA_V3_FLEX_GEOM_104D),
        train_sessions=train_sessions,
        val_sessions=[args.val_session],
        test_sessions=[args.reserved_test_session],
    )

    comparison = compare_v2_candidates_with_session_cv(
        args.processed_dir,
        args.models_dir,
    )

    output: dict = {
        "manifest": manifest,
        "candidate_comparison": comparison,
    }

    if args.evaluate_reserved_test:
        selected_ckpt = Path(comparison["selected_checkpoint"])
        selected_schema = comparison["selected_schema"]
        npz_v2 = np.load(args.processed_dir / f"dataset_{selected_schema}.npz", allow_pickle=False)
        v2_test_report = evaluate_checkpoint(selected_ckpt, npz_v2["X_test"], npz_v2["y_test"])

        # Compare read-only against preserved V1 pilot checkpoint on the same reserved test session
        v1_test_report = None
        if DEFAULT_SELECTED_CHECKPOINT_PATH.is_file():
            npz_84 = np.load(
                args.processed_dir / f"dataset_{SCHEMA_V2_GEOM_84D}.npz",
                allow_pickle=False,
            )
            v1_test_report = evaluate_checkpoint(
                DEFAULT_SELECTED_CHECKPOINT_PATH,
                npz_84["X_test"],
                npz_84["y_test"],
            )

        final_report = {
            "project": "NRL_ARGUS",
            "evaluation_protocol": "single_reserved_test_evaluation_after_dev_loso_selection",
            "reserved_test_session": args.reserved_test_session,
            "val_session": args.val_session,
            "train_sessions": train_sessions,
            "v2_selected_checkpoint": str(selected_ckpt),
            "v2_test_evaluation": v2_test_report,
            "preserved_v1_pilot_on_reserved_test": v1_test_report,
        }
        args.final_report.parent.mkdir(parents=True, exist_ok=True)
        args.final_report.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
        output["final_evaluation"] = final_report

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
