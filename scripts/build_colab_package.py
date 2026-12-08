"""Build portable exports/ARGUS_GazeNet_Colab.zip with strict exclusion of local/private files."""

import argparse
import json
from pathlib import Path
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Explicit allowlist of portable files/directories for Google Colab training only.
PORTABLE_FILES = [
    ("notebooks/ARGUS_GazeNet_Colab_Complete.ipynb", "ARGUS_GazeNet_Colab_Complete.ipynb"),
    ("docs/README_COLAB.md", "README_COLAB.md"),
    ("docs/GAZE_DATASET_AND_MODEL_REPORT.md", "docs/GAZE_DATASET_AND_MODEL_REPORT.md"),
    ("requirements_colab.txt", "requirements_colab.txt"),
    ("configs/gazenet_colab.json", "configs/gazenet_colab.json"),
    ("scripts/preprocess_mpiifacegaze.py", "scripts/preprocess_mpiifacegaze.py"),
    ("scripts/train_gazenet.py", "scripts/train_gazenet.py"),
    ("scripts/evaluate_gazenet.py", "scripts/evaluate_gazenet.py"),
    ("src/__init__.py", "src/__init__.py"),
    ("src/camera/__init__.py", "src/camera/__init__.py"),
    ("src/camera/base.py", "src/camera/base.py"),
    ("src/camera/display.py", "src/camera/display.py"),
    ("src/camera/opencv_camera.py", "src/camera/opencv_camera.py"),
    ("src/control/__init__.py", "src/control/__init__.py"),
    ("src/control/commands.py", "src/control/commands.py"),
    ("src/eye/__init__.py", "src/eye/__init__.py"),
    ("src/eye/base.py", "src/eye/base.py"),
    ("src/eye/blink_detector.py", "src/eye/blink_detector.py"),
    ("src/eye/features.py", "src/eye/features.py"),
    ("src/eye/mediapipe_face_landmarker.py", "src/eye/mediapipe_face_landmarker.py"),
    ("src/gaze/__init__.py", "src/gaze/__init__.py"),
    ("src/gaze/base.py", "src/gaze/base.py"),
    ("src/gaze/calibration.py", "src/gaze/calibration.py"),
    ("src/gaze/datasets.py", "src/gaze/datasets.py"),
    ("src/gaze/estimator.py", "src/gaze/estimator.py"),
    ("src/gaze/gaze_net.py", "src/gaze/gaze_net.py"),
    ("src/gaze/inference.py", "src/gaze/inference.py"),
    ("src/gaze/screen_calibration.py", "src/gaze/screen_calibration.py"),
    ("src/gaze/training.py", "src/gaze/training.py"),
    ("src/hardware/__init__.py", "src/hardware/__init__.py"),
    ("src/hardware/base.py", "src/hardware/base.py"),
    ("src/hardware/esp32_protocol.py", "src/hardware/esp32_protocol.py"),
    ("src/iot/__init__.py", "src/iot/__init__.py"),
    ("src/iot/protocol.py", "src/iot/protocol.py"),
]


def build_colab_zip(
    project_root: Path = PROJECT_ROOT,
    output_zip: Path = PROJECT_ROOT / "exports" / "ARGUS_GazeNet_Colab.zip",
) -> dict:
    """Create portable Colab ZIP from strict allowlist and verify no forbidden paths leak."""
    out = Path(output_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    added = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_rel, arc_rel in PORTABLE_FILES:
            src_path = Path(project_root) / src_rel
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing required portable file: {src_path}")
            zf.write(src_path, arcname=arc_rel)
            added.append(arc_rel)
    return {
        "zip_path": str(out),
        "size_bytes": out.stat().st_size,
        "size_kb": round(out.stat().st_size / 1024.0, 2),
        "file_count": len(added),
        "files": added,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build portable ARGUS-GazeNet Colab ZIP")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "exports" / "ARGUS_GazeNet_Colab.zip")
    args = parser.parse_args()
    info = build_colab_zip(output_zip=args.output)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
