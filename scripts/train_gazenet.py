"""Train ARGUS-GazeNet on preprocessed gaze shards or run preprocessing smoke test."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.datasets import DATASET_ADAPTERS, load_prepared_gaze_npz
from src.gaze.training import (
    GazeTrainingConfig,
    benchmark_gazenet_cpu_latency,
    check_onnx_export_feasibility,
    evaluate_gazenet,
    run_gazenet_preprocessing_smoke_test,
    select_best_gazenet_candidate_on_val,
    train_gazenet,
)
from src.gaze.gaze_net import load_gazenet_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ARGUS-GazeNet training & smoke-test pipeline")
    parser.add_argument("--smoke-test", action="store_true", help="Run fixture preprocessing + 2-epoch smoke test")
    parser.add_argument("--inspect-dataset", choices=tuple(DATASET_ADAPTERS.keys()), default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--npz", type=Path, default=None, help="Preprocessed gaze shard .npz path")
    parser.add_argument("--output-dir", type=Path, default=Path("models/gaze_net"))
    parser.add_argument("--backbone", choices=("ds_cnn", "mobilenet_v3_small"), default="ds_cnn")
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--compare-candidates", action="store_true", help="Compare ds_cnn vs mobilenet_v3_small on val split")
    parser.add_argument("--resume", action="store_true", help="Resume from argus_gazenet_resume_state.pt if present")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pilot-max-train", type=int, default=40000)
    parser.add_argument("--pilot-max-val", type=int, default=8000)
    parser.add_argument("--onnx-out", type=Path, default=None)
    parser.add_argument("--smoke-report", type=Path, default=Path("reports/gazenet_smoke_test.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.inspect_dataset is not None:
        if args.dataset_dir is None:
            print("[ERROR] --dataset-dir is required with --inspect-dataset", file=sys.stderr)
            return 1
        info = DATASET_ADAPTERS[args.inspect_dataset].inspect_root(args.dataset_dir)
        print(json.dumps(info, indent=2))
        return 0

    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = run_gazenet_preprocessing_smoke_test(Path(tmpdir))
        args.smoke_report.parent.mkdir(parents=True, exist_ok=True)
        args.smoke_report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    if args.npz is None or not args.npz.is_file():
        print(
            "[ERROR] Provide --npz <prepared_gaze_dataset.npz> for real training, or --smoke-test.",
            file=sys.stderr,
        )
        return 1

    splits = load_prepared_gaze_npz(
        args.npz,
        pilot_max_train=args.pilot_max_train,
        pilot_max_val=args.pilot_max_val,
    )
    if "train" not in splits or "val" not in splits:
        print("[ERROR] NPZ must contain train and val splits", file=sys.stderr)
        return 1

    if args.compare_candidates:
        cand_summaries = {}
        for cand_name, b_name, pre in (
            ("ds_cnn_97k", "ds_cnn", False),
            ("mobilenet_v3_small_imagenet_tl", "mobilenet_v3_small", True),
        ):
            cfg = GazeTrainingConfig(
                backbone=b_name,
                pretrained_backbone=pre,
                epochs=min(30, args.epochs),
                batch_size=args.batch_size,
                lr=args.lr,
                pilot_max_train=args.pilot_max_train,
                pilot_max_val=args.pilot_max_val,
            )
            c_dir = args.output_dir / cand_name
            tr_info = train_gazenet(splits["train"], splits["val"], output_dir=c_dir, config=cfg, resume=args.resume)
            best_m, _ = load_gazenet_checkpoint(Path(tr_info["best_checkpoint"]))
            tr_info["cpu_latency_ms"] = benchmark_gazenet_cpu_latency(best_m, n_iters=50)
            cand_summaries[cand_name] = tr_info
        res = select_best_gazenet_candidate_on_val(cand_summaries)
        selected_ckpt = Path(res["selected_checkpoint"])
        if "test" in splits:
            best_model, _ = load_gazenet_checkpoint(selected_ckpt)
            res["independent_test_evaluation"] = evaluate_gazenet(best_model, splits["test"], batch_size=args.batch_size)
            res["onnx_feasibility"] = check_onnx_export_feasibility(best_model, onnx_out_path=args.onnx_out)
    else:
        cfg = GazeTrainingConfig(
            backbone=args.backbone,
            pretrained_backbone=args.pretrained_backbone,
            epochs=min(30, args.epochs),
            batch_size=args.batch_size,
            lr=args.lr,
            pilot_max_train=args.pilot_max_train,
            pilot_max_val=args.pilot_max_val,
        )
        res = train_gazenet(splits["train"], splits["val"], output_dir=args.output_dir, config=cfg, resume=args.resume)
        best_model, _ = load_gazenet_checkpoint(Path(res["best_checkpoint"]))
        res["cpu_latency_ms"] = benchmark_gazenet_cpu_latency(best_model, n_iters=50)
        if "test" in splits:
            res["test_evaluation"] = evaluate_gazenet(best_model, splits["test"], batch_size=args.batch_size)
        res["onnx_feasibility"] = check_onnx_export_feasibility(best_model, onnx_out_path=args.onnx_out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
