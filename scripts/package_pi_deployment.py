"""Build lightweight Raspberry Pi 4B runtime deployment bundle excluding datasets & experimental bloat."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNTIME_ROOT_FILES: Tuple[str, ...] = (
    "main.py",
    "requirements_pi.txt",
)

RUNTIME_CONFIG_FILES: Tuple[str, ...] = (
    "configs/default.json",
    "configs/pi4_deployment.json",
    "configs/argus_reach_profiles.json",
    "configs/gesture_vocabulary.json",
    "configs/gesture_vocabulary_p16_reach.json",
    "configs/gaze_model_registry.json",
)

RUNTIME_SCRIPT_FILES: Tuple[str, ...] = (
    "scripts/argus_launcher.py",
    "scripts/diagnose_pi_runtime.py",
    "scripts/install_raspberry_pi.sh",
    "scripts/launch_argus.sh",
    "scripts/run_argus.py",
    "scripts/run_argus_launcher.py",
    "scripts/run_companion.py",
    "scripts/run_dashboard.py",
    "scripts/run_eye_diagnostic.py",
    "scripts/run_hand_simulator_live.py",
    "scripts/run_pi_deployment.py",
    "scripts/run_simulator.py",
    "scripts/run_watch_replay.py",
)

SELECTED_RUNTIME_MODELS: Tuple[str, ...] = (
    "models/eye/face_landmarker.task",
    "models/hand/hand_landmarker.task",
    "models/hand_v2/hand_mlp_v2_selected.pt",
    "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx",
    "models/gaze/screen_calibration_geometric.json",
    "models/gaze/screen_calibration_gazenet_ds_cnn_onnx.json",
)

EXCLUDED_DIRECTORIES: Tuple[str, ...] = (
    "data",
    ".venv",
    ".git",
    "exports",
    "models/gaze_net_exp",
    "models/gaze_net_v3",
    "models/hand_v3",
    "models/gaze_net/mobilenetv3_full",
    "models/gaze/backups",
)


def _should_skip_tree_file(p: Path) -> bool:
    parts = set(p.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts or ".git" in parts:
        return True
    if p.suffix in (".pyc", ".pyo", ".tmp"):
        return True
    return False


def collect_pi_runtime_manifest(repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Compute exact file list and total byte footprint of the stripped Pi runtime bundle."""
    root = Path(repo_root)
    rel_files: List[Path] = []

    for rel in RUNTIME_ROOT_FILES + RUNTIME_CONFIG_FILES + RUNTIME_SCRIPT_FILES + SELECTED_RUNTIME_MODELS:
        cand = root / rel
        if cand.is_file():
            rel_files.append(Path(rel))

    for dir_rel in ("src", "assets/pictograms"):
        d = root / dir_rel
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and not _should_skip_tree_file(p):
                    rel_files.append(p.relative_to(root))

    unique_rels = sorted(set(rel_files))
    total_bytes = sum((root / rf).stat().st_size for rf in unique_rels)
    by_top: Dict[str, int] = {}
    for rf in unique_rels:
        top = rf.parts[0]
        by_top[top] = by_top.get(top, 0) + (root / rf).stat().st_size

    return {
        "file_count": len(unique_rels),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "breakdown_mb": {k: round(v / (1024.0 * 1024.0), 3) for k, v in sorted(by_top.items())},
        "excluded_directories": list(EXCLUDED_DIRECTORIES),
        "files": [str(rf) for rf in unique_rels],
    }


def build_pi_runtime_bundle(
    output_dir: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Stage lightweight ARM64 Raspberry Pi 4B runtime files + SHA-256 manifest into output_dir."""
    out = Path(output_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {out} (pass overwrite=True)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(repo_root)
    manifest = collect_pi_runtime_manifest(root)
    hashes: Dict[str, str] = {}
    for rel_str in manifest["files"]:
        src = root / rel_str
        dst = out / rel_str
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[rel_str] = hashlib.sha256(src.read_bytes()).hexdigest()

    bundle_meta = {
        **manifest,
        "sha256": hashes,
        "stable_gaze_baseline": "gazenet_ds_cnn_onnx (FP32 CPUExecutionProvider)",
        "quantization_policy": "Experimental only; INT8 requires numerical parity & accuracy validation before promotion.",
        "physical_motor_output": "STOP",
    }
    (out / "PI_RUNTIME_MANIFEST.json").write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")
    return bundle_meta


def verify_pi_bundle_completeness(bundle_dir: Path) -> Dict[str, Any]:
    """Verify every file in PI_RUNTIME_MANIFEST.json exists, passes SHA-256, and includes all launch scripts."""
    bdir = Path(bundle_dir)
    manifest_p = bdir / "PI_RUNTIME_MANIFEST.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_p}")
    meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    hashes: Dict[str, str] = meta.get("sha256", {})
    missing = [rel for rel in hashes if not (bdir / rel).is_file()]
    mismatched = [
        rel
        for rel, exp in hashes.items()
        if (bdir / rel).is_file() and hashlib.sha256((bdir / rel).read_bytes()).hexdigest() != exp
    ]
    missing_scripts = [s for s in RUNTIME_SCRIPT_FILES if not (bdir / s).is_file()]
    return {
        "valid": (not missing) and (not mismatched) and (not missing_scripts),
        "verified_files": len(hashes) - len(missing) - len(mismatched),
        "missing_files": missing,
        "hash_mismatches": mismatched,
        "missing_launch_scripts": missing_scripts,
        "total_mb": meta.get("total_mb"),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Package lightweight NRL_ARGUS Raspberry Pi 4B runtime")
    p.add_argument("--out-dir", type=Path, default=None, help="Target output directory to populate (omit for dry-run size check)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.out_dir is None:
        info = collect_pi_runtime_manifest()
        print(json.dumps(info, indent=2))
        return 0
    meta = build_pi_runtime_bundle(args.out_dir, overwrite=bool(args.overwrite))
    print(f"Staged lightweight Pi 4B runtime bundle -> {args.out_dir} ({meta['file_count']} files, {meta['total_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
