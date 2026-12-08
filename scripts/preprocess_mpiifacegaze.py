"""Convert genuine MPIIFaceGaze dataset into participant-split NPZ for ARGUS-GazeNet."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.datasets import preprocess_mpiifacegaze_to_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess authorized MPIIFaceGaze dataset to NPZ")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root folder containing p00..p14")
    parser.add_argument("--output-npz", type=Path, required=True, help="Destination .npz file")
    parser.add_argument("--max-per-participant", type=int, default=None, help="Optional cap per participant")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-out", type=Path, default=None, help="Optional JSON stats report")
    parser.add_argument("--vis-out", type=Path, default=None, help="Optional PNG sample inspection grid")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        stats = preprocess_mpiifacegaze_to_npz(
            args.dataset_dir,
            args.output_npz,
            max_samples_per_participant=args.max_per_participant,
            seed=args.seed,
            stats_out=args.stats_out,
            vis_out=args.vis_out,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] MPIIFaceGaze preprocessing failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
