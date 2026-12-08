"""Evaluate a trained ARGUS-GazeNet checkpoint on cross-dataset or held-out NPZ splits."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.datasets import load_prepared_gaze_npz
from src.gaze.gaze_net import load_gazenet_checkpoint
from src.gaze.training import check_onnx_export_feasibility, evaluate_gazenet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ARGUS-GazeNet checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--check-onnx", action="store_true")
    parser.add_argument("--onnx-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--return-errors", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        model, payload = load_gazenet_checkpoint(args.checkpoint)
        splits = load_prepared_gaze_npz(args.npz)
        if args.split not in splits:
            raise ValueError(f"Split {args.split!r} missing in {args.npz}")
        metrics = evaluate_gazenet(
            model, splits[args.split], batch_size=args.batch_size, return_errors=args.return_errors
        )
        report = {
            "checkpoint": str(args.checkpoint),
            "dataset_npz": str(args.npz),
            "split": args.split,
            "backbone": payload["config"]["backbone"],
            "metrics": metrics,
        }
        if args.check_onnx:
            report["onnx_feasibility"] = check_onnx_export_feasibility(model, onnx_out_path=args.onnx_out)
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
