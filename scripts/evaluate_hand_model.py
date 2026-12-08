"""Evaluate a trained hand gesture checkpoint on validation or untouched test split."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import DEFAULT_PROCESSED_DATA_DIR
from src.hand.model import DEFAULT_SELECTED_CHECKPOINT_PATH, load_hand_checkpoint
from src.hand.training import evaluate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved hand gesture checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_SELECTED_CHECKPOINT_PATH,
        help="Path to model checkpoint (default: models/hand/hand_mlp_selected.pt)",
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DATA_DIR)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        _, payload = load_hand_checkpoint(args.checkpoint)
        schema = payload["feature_schema_version"]
        npz_path = args.processed_dir / f"dataset_{schema}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Matching dataset split file missing: {npz_path}")
        data = np.load(npz_path, allow_pickle=False)
        report = evaluate_checkpoint(
            args.checkpoint,
            data[f"X_{args.split}"],
            data[f"y_{args.split}"],
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({"split": args.split, **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
