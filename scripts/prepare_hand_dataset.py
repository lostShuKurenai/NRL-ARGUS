"""Prepare and validate genuine hand landmark datasets into grouped NPZ splits."""

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import (
    DEFAULT_PROCESSED_DATA_DIR,
    DEFAULT_RAW_DATA_DIR,
    export_prepared_dataset,
    load_raw_sessions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate & split genuine hand landmark dataset")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = export_prepared_dataset(
            raw_root=args.raw_dir,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    except ValueError as exc:
        _, diag = load_raw_sessions(args.raw_dir)
        n_sess = diag["session_count"]
        print(f"[ERROR] Dataset preparation aborted: {exc}", file=sys.stderr)
        print(
            f"[INFO] Current valid sessions: {n_sess} "
            f"(need >= 3 for pilot 1/1/1 split; 6 recommended for 4/1/1 split).",
            file=sys.stderr,
        )
        if n_sess < 3:
            next_s = n_sess + 1
            print(
                f"[HINT] Collect next independent session with:\n"
                f"       python scripts/collect_hand_dataset.py --participant-id p001 "
                f"--session-id {time.strftime('%Y%m%d')}_s{next_s:02d}",
                file=sys.stderr,
            )
        return 1

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
