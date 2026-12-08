"""Train and compare PyTorch hand gesture models on grouped genuine datasets."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hand.dataset import DEFAULT_PROCESSED_DATA_DIR
from src.hand.training import TrainingConfig, compare_feature_schemas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & compare 63D/84D/86D hand models")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=Path("models/hand"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = TrainingConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    try:
        summary = compare_feature_schemas(args.processed_dir, args.models_dir, config=cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Training aborted: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
