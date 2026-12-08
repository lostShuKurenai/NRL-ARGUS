"""Build a separately versioned V3 Google Colab research package without touching V2 Colab assets."""

import json
from pathlib import Path
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

V3_NOTEBOOK_PATH = Path("notebooks/ARGUS_GazeNet_V3_Research.ipynb")
V3_ZIP_PATH = Path("exports/ARGUS_GazeNet_V3_Colab.zip")


def _cell(source_lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in source_lines[:-1]] + [source_lines[-1]],
    }


def build_v3_research_notebook(dest: Path = V3_NOTEBOOK_PATH) -> Path:
    cells = [
        _cell(["# NRL_ARGUS GazeNet V3 Experimental Research Notebook (SE-DSCNN + Eye Interaction + Uncertainty)", "import torch", "print('CUDA:', torch.cuda.is_available(), 'PyTorch:', torch.__version__)"]),
        _cell(["from pathlib import Path", "import zipfile", "PKG = Path('ARGUS_GazeNet_V3_Colab.zip')", "assert PKG.is_file(), 'Upload ARGUS_GazeNet_V3_Colab.zip next to notebook'", "with zipfile.ZipFile(PKG) as zf:", "    zf.extractall('argus_v3_pkg')", "import sys; sys.path.insert(0, 'argus_v3_pkg')"]),
        _cell(["from src.gaze.gaze_net_v3 import ARGUSGazeNetV3, gazenet_v3_uncertainty_loss, benchmark_v3_fp32_vs_int8_and_onnx", "model = ARGUSGazeNetV3()", "print('V3 Quantization & Latency Report:', benchmark_v3_fp32_vs_int8_and_onnx(model))"]),
        _cell(["# Mount Drive & point MPII_ZIP to your authorized MPIIFaceGaze.zip, then preprocess & train V3 cleanly without modifying V2 exports."]),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "cells": cells,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return dest


def build_v3_colab_zip(zip_path: Path = V3_ZIP_PATH) -> Path:
    nb_p = build_v3_research_notebook()
    include_files = [
        Path("src/__init__.py"),
        Path("src/eye/__init__.py"),
        Path("src/eye/base.py"),
        Path("src/eye/features.py"),
        Path("src/gaze/__init__.py"),
        Path("src/gaze/base.py"),
        Path("src/gaze/calibration.py"),
        Path("src/gaze/datasets.py"),
        Path("src/gaze/gaze_net.py"),
        Path("src/gaze/gaze_net_v3.py"),
        Path("src/gaze/training.py"),
        Path("configs/gazenet_v3_colab.json"),
        Path("requirements_colab.txt"),
        nb_p,
    ]
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in include_files:
            if f.is_file():
                zf.write(f, arcname=str(f))
    return zip_path


if __name__ == "__main__":
    out = build_v3_colab_zip()
    print(json.dumps({"v3_zip": str(out), "bytes": out.stat().st_size, "notebook": str(V3_NOTEBOOK_PATH)}))
