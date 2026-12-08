"""Training, angular evaluation, cross-dataset evaluation, and ONNX export check for ARGUS-GazeNet."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.gaze.datasets import InMemoryGazeDataset, preprocess_eye_crop, split_participants_disjoint
from src.gaze.gaze_net import (
    ARGUSGazeNet,
    ARGUSGazeNetConfig,
    EYE_CROP_HEIGHT,
    EYE_CROP_WIDTH,
    FACE_GEOM_DIM,
    angular_error_deg,
    count_parameters,
    load_gazenet_checkpoint,
    save_gazenet_checkpoint,
    yaw_pitch_to_vector,
)


@dataclass(frozen=True)
class GazeTrainingConfig:
    """Hyperparameters for ARGUS-GazeNet pilot/full GPU or CPU training."""

    seed: int = 42
    backbone: str = "ds_cnn"
    pretrained_backbone: bool = False
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 7
    dropout: float = 0.2
    use_amp: bool = True
    pilot_max_train: Optional[int] = 40000
    pilot_max_val: Optional[int] = 8000


def gaze_geodesic_loss(pred_yp: torch.Tensor, target_yp: torch.Tensor) -> torch.Tensor:
    """SmoothL1 on [yaw, pitch] + 0.20 * cosine angular alignment loss."""
    smooth = nn.functional.smooth_l1_loss(pred_yp, target_yp, beta=0.05)
    u_pred = yaw_pitch_to_vector(pred_yp)
    u_true = yaw_pitch_to_vector(target_yp)
    cos_loss = (1.0 - torch.sum(u_pred * u_true, dim=-1)).mean()
    return smooth + 0.20 * cos_loss


def evaluate_gazenet(
    model: ARGUSGazeNet,
    dataset: InMemoryGazeDataset,
    *,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
    return_errors: bool = False,
) -> Dict[str, Any]:
    """Evaluate angular error (deg), yaw/pitch MAE, and per-participant metrics on a split."""
    dev = device or torch.device("cpu")
    model.eval()
    model.to(dev)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    ang_errors: List[np.ndarray] = []
    yaw_errs: List[np.ndarray] = []
    pitch_errs: List[np.ndarray] = []
    losses: List[float] = []

    with torch.no_grad():
        for le, re, fg, yp in loader:
            le, re, fg, yp = le.to(dev), re.to(dev), fg.to(dev), yp.to(dev)
            pred = model(le, re, fg)
            losses.append(float(gaze_geodesic_loss(pred, yp).item()) * len(yp))
            ang = angular_error_deg(pred, yp).cpu().numpy()
            ang_errors.append(ang)
            diff_deg = torch.abs(pred - yp).cpu().numpy() * (180.0 / math.pi)
            yaw_errs.append(diff_deg[:, 0])
            pitch_errs.append(diff_deg[:, 1])

    all_ang = np.concatenate(ang_errors) if ang_errors else np.zeros((0,), dtype=np.float32)
    all_yaw = np.concatenate(yaw_errs) if yaw_errs else np.zeros((0,), dtype=np.float32)
    all_pitch = np.concatenate(pitch_errs) if pitch_errs else np.zeros((0,), dtype=np.float32)
    n = max(1, len(all_ang))

    per_participant: Dict[str, Dict[str, Any]] = {}
    pids = getattr(dataset, "participant_ids", None)
    if pids is not None and len(pids) == len(all_ang):
        pid_arr = np.array(pids)
        for pid in sorted(set(pids)):
            mask = pid_arr == pid
            sub = all_ang[mask]
            per_participant[str(pid)] = {
                "samples": int(np.sum(mask)),
                "mean_angular_error_deg": round(float(np.mean(sub)), 4),
                "median_angular_error_deg": round(float(np.median(sub)), 4),
                "p95_angular_error_deg": round(float(np.percentile(sub, 95)), 4),
            }

    out: Dict[str, Any] = {
        "samples": int(len(all_ang)),
        "loss": round(sum(losses) / n, 5),
        "mean_angular_error_deg": round(float(np.mean(all_ang)), 4) if len(all_ang) else 0.0,
        "median_angular_error_deg": round(float(np.median(all_ang)), 4) if len(all_ang) else 0.0,
        "p95_angular_error_deg": round(float(np.percentile(all_ang, 95)), 4) if len(all_ang) else 0.0,
        "yaw_mae_deg": round(float(np.mean(all_yaw)), 4) if len(all_yaw) else 0.0,
        "pitch_mae_deg": round(float(np.mean(all_pitch)), 4) if len(all_pitch) else 0.0,
        "per_participant": per_participant,
    }
    if return_errors:
        out["errors_deg"] = [round(float(v), 4) for v in all_ang]
    return out


def train_gazenet(
    train_ds: InMemoryGazeDataset,
    val_ds: InMemoryGazeDataset,
    *,
    output_dir: Path,
    config: Optional[GazeTrainingConfig] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train ARGUS-GazeNet on GPU or CPU with early stopping, history, and resume state."""
    cfg = config or GazeTrainingConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.use_amp and device.type == "cuda")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "argus_gazenet_best.pt"
    resume_ckpt = out_dir / "argus_gazenet_resume_state.pt"

    resume_state = None
    if resume and resume_ckpt.is_file():
        loaded_state = torch.load(resume_ckpt, map_location=device, weights_only=False)
        if loaded_state.get("backbone") == cfg.backbone:
            resume_state = loaded_state

    model = ARGUSGazeNet(
        ARGUSGazeNetConfig(
            backbone=cfg.backbone,
            pretrained_backbone=bool(cfg.pretrained_backbone and resume_state is None),
            dropout=cfg.dropout,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    train_loader = DataLoader(train_ds, batch_size=min(cfg.batch_size, len(train_ds)), shuffle=True)

    start_epoch = 1
    best_val_ang = float("inf")
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    no_improve = 0
    history: List[Dict[str, Any]] = []
    resumed_from_epoch = 0

    if resume_state is not None:
        model.load_state_dict(resume_state["model_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        resumed_from_epoch = int(resume_state["epoch"])
        start_epoch = resumed_from_epoch + 1
        best_val_ang = float(resume_state["best_val_ang"])
        best_epoch = int(resume_state["best_epoch"])
        best_metrics = dict(resume_state.get("best_metrics", {}))
        no_improve = int(resume_state["no_improve"])
        history = list(resume_state.get("history", []))

    for epoch in range(start_epoch, cfg.epochs + 1):
        if no_improve >= cfg.patience:
            break
        model.train()
        running_loss = 0.0
        for le, re, fg, yp in train_loader:
            le, re, fg, yp = le.to(device), re.to(device), fg.to(device), yp.to(device)
            optimizer.zero_grad()
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(le, re, fg)
                    loss = gaze_geodesic_loss(pred, yp)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(le, re, fg)
                loss = gaze_geodesic_loss(pred, yp)
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item()) * len(yp)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_metrics = evaluate_gazenet(model, val_ds, batch_size=cfg.batch_size, device=device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": val_metrics["loss"],
                "val_mean_angular_error_deg": val_metrics["mean_angular_error_deg"],
                "val_median_angular_error_deg": val_metrics["median_angular_error_deg"],
            }
        )

        if val_metrics["mean_angular_error_deg"] < best_val_ang - 1e-4:
            best_val_ang = val_metrics["mean_angular_error_deg"]
            best_epoch = epoch
            best_metrics = val_metrics
            no_improve = 0
            save_gazenet_checkpoint(best_ckpt, model=model, metrics=val_metrics, epoch=epoch)
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "backbone": cfg.backbone,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_ang": best_val_ang,
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "no_improve": no_improve,
                "history": history,
            },
            resume_ckpt,
        )
        if no_improve >= cfg.patience:
            break

    hist_path = out_dir / "training_history.json"
    hist_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    return {
        "device": str(device),
        "amp_enabled": use_amp,
        "backbone": cfg.backbone,
        "resumed_from_epoch": resumed_from_epoch,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_checkpoint": str(best_ckpt),
        "resume_checkpoint": str(resume_ckpt),
        "history_path": str(hist_path),
        "best_validation_metrics": best_metrics,
    }


def check_onnx_export_feasibility(
    model: ARGUSGazeNet,
    *,
    onnx_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export to ONNX and compare PyTorch vs ONNX Runtime outputs when packages are available."""
    model_cpu = model.to("cpu").eval()
    le = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    re = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    fg = torch.randn(1, FACE_GEOM_DIM)

    try:
        import onnx  # noqa: F401
    except ImportError:
        return {
            "onnx_package_installed": False,
            "export_attempted": False,
            "feasible": True,
            "note": "Model uses ONNX-standard ops (Conv2d, BatchNorm2d, SiLU, Linear, LayerNorm, flip, cat); install `onnx` + `onnxruntime` to write .onnx.",
        }

    out = Path(onnx_out_path) if onnx_out_path is not None else Path("/tmp/argus_gazenet_smoke.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            model_cpu,
            (le, re, fg),
            str(out),
            input_names=["left_eye", "right_eye", "face_geom"],
            output_names=["yaw_pitch_rad"],
            dynamic_axes={"left_eye": {0: "batch"}, "right_eye": {0: "batch"}, "face_geom": {0: "batch"}},
            opset_version=17,
        )
        size_kb = round(out.stat().st_size / 1024.0, 2)
        parity: Dict[str, Any] = {"onnxruntime_checked": False}
        try:
            import onnxruntime as ort

            with torch.no_grad():
                pt_out = model_cpu(le, re, fg).numpy()
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            ort_out = sess.run(
                ["yaw_pitch_rad"],
                {"left_eye": le.numpy(), "right_eye": re.numpy(), "face_geom": fg.numpy()},
            )[0]
            diff = np.abs(pt_out - ort_out)
            parity = {
                "onnxruntime_checked": True,
                "max_abs_diff": float(np.max(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "parity_passed": bool(np.max(diff) < 1e-4),
            }
        except ImportError:
            pass

        if onnx_out_path is None:
            out.unlink(missing_ok=True)
        return {
            "onnx_package_installed": True,
            "export_attempted": True,
            "export_succeeded": True,
            "onnx_size_kb": size_kb,
            **parity,
        }
    except Exception as exc:
        return {
            "onnx_package_installed": True,
            "export_attempted": True,
            "export_succeeded": False,
            "error": str(exc),
        }


def benchmark_gazenet_cpu_latency(model: ARGUSGazeNet, *, n_iters: int = 100) -> Dict[str, float]:
    """Measure single-sample CPU inference latency in milliseconds."""
    model_cpu = model.to("cpu").eval()
    le = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    re = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    fg = torch.randn(1, FACE_GEOM_DIM)
    latencies: List[float] = []
    with torch.no_grad():
        for _ in range(10):
            _ = model_cpu(le, re, fg)
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = model_cpu(le, re, fg)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
    return {
        "avg_ms": round(float(np.mean(ordered)), 3),
        "median_ms": round(float(np.median(ordered)), 3),
        "p95_ms": round(float(p95), 3),
    }


def select_best_gazenet_candidate_on_val(candidate_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Select best ARGUS-GazeNet candidate using validation angular error, size, and CPU latency."""
    best_name = None
    best_key = (float("inf"), float("inf"), float("inf"))
    for name, info in candidate_summaries.items():
        val_ang = float(info["best_validation_metrics"]["mean_angular_error_deg"])
        lat_ms = float(info["cpu_latency_ms"]["avg_ms"])
        params = float(info["parameters"]["total_params"])
        key = (round(val_ang, 2), lat_ms, params)
        if key < best_key:
            best_key = key
            best_name = name
    return {
        "selection_basis": "validation_angular_error_latency_and_size (test_split_untouched)",
        "selected_candidate": best_name,
        "selected_checkpoint": candidate_summaries[best_name]["best_checkpoint"] if best_name else None,
        "candidates": candidate_summaries,
    }


def run_gazenet_preprocessing_smoke_test(output_dir: Path) -> Dict[str, Any]:
    """Run an end-to-end preprocessing, split, 2-epoch mini-batch, and ONNX feasibility smoke test.

    Uses small deterministic fixture images (not real human dataset training).
    """
    rng = np.random.default_rng(42)
    n_subjects = 6
    samples_per_subj = 8
    participant_ids: List[str] = []
    le_all, re_all, fg_all, yp_all = [], [], [], []

    for s_idx in range(n_subjects):
        pid = f"smoke_p{s_idx:02d}"
        for _ in range(samples_per_subj):
            participant_ids.append(pid)
            le_all.append(rng.integers(0, 255, size=(EYE_CROP_HEIGHT, EYE_CROP_WIDTH, 3), dtype=np.uint8))
            re_all.append(rng.integers(0, 255, size=(EYE_CROP_HEIGHT, EYE_CROP_WIDTH, 3), dtype=np.uint8))
            fg_all.append(rng.normal(0.0, 0.2, size=(FACE_GEOM_DIM,)).astype(np.float32))
            yp_all.append(rng.uniform(-0.35, 0.35, size=(2,)).astype(np.float32))

    splits = split_participants_disjoint(participant_ids, seed=42)
    p_arr = np.array(participant_ids)
    tr_idx = [i for i, p in enumerate(p_arr) if p in set(splits["train"])]
    val_idx = [i for i, p in enumerate(p_arr) if p in set(splits["val"])]
    te_idx = [i for i, p in enumerate(p_arr) if p in set(splits["test"])]

    le_arr, re_arr, fg_arr, yp_arr = np.stack(le_all), np.stack(re_all), np.stack(fg_all), np.stack(yp_all)
    ds_tr = InMemoryGazeDataset(le_arr[tr_idx], re_arr[tr_idx], fg_arr[tr_idx], yp_arr[tr_idx], augment=True)
    ds_val = InMemoryGazeDataset(le_arr[val_idx], re_arr[val_idx], fg_arr[val_idx], yp_arr[val_idx], augment=False)
    ds_te = InMemoryGazeDataset(le_arr[te_idx], re_arr[te_idx], fg_arr[te_idx], yp_arr[te_idx], augment=False)

    # Verify tensor preprocessing shape on 1 sample
    s_le, s_re, s_fg, s_yp = ds_tr[0]
    assert s_le.shape == (3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    assert s_re.shape == (3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    assert s_fg.shape == (FACE_GEOM_DIM,)
    assert s_yp.shape == (2,)

    train_res = train_gazenet(
        ds_tr,
        ds_val,
        output_dir=Path(output_dir),
        config=GazeTrainingConfig(epochs=2, batch_size=8, patience=2),
    )
    loaded_model, _ = load_gazenet_checkpoint(Path(train_res["best_checkpoint"]))
    test_eval = evaluate_gazenet(loaded_model, ds_te, batch_size=8)

    # CPU single-sample latency check
    x_le = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    x_re = torch.randn(1, 3, EYE_CROP_HEIGHT, EYE_CROP_WIDTH)
    x_fg = torch.randn(1, FACE_GEOM_DIM)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(50):
            _ = loaded_model(x_le, x_re, x_fg)
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    onnx_check = check_onnx_export_feasibility(loaded_model)
    return {
        "smoke_test_scope": "synthetic_fixture_pipeline_smoke_test_only (NOT real gaze accuracy)",
        "participant_splits": splits,
        "preprocessed_tensor_shapes": {
            "left_eye": list(s_le.shape),
            "right_eye": list(s_re.shape),
            "face_geom": list(s_fg.shape),
            "yaw_pitch": list(s_yp.shape),
        },
        "training_smoke": train_res,
        "test_pipeline_check": test_eval,
        "cpu_batch1_avg_ms": round(cpu_ms, 3),
        "onnx_feasibility": onnx_check,
    }
