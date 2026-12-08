"""Verification tests for MPIIFaceGaze preprocessing, resume training, and portable Colab ZIP."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from src.gaze.datasets import (
    InMemoryGazeDataset,
    MPIIFaceGazeAdapter,
    preprocess_mpiifacegaze_to_npz,
)
from src.gaze.gaze_net import EYE_CROP_HEIGHT, EYE_CROP_WIDTH, FACE_GEOM_DIM
from src.gaze.training import (
    GazeTrainingConfig,
    evaluate_gazenet,
    select_best_gazenet_candidate_on_val,
    train_gazenet,
)


class TestColabPackageAndMPIIFaceGaze(unittest.TestCase):
    """Verify portable ZIP extraction, notebook AST, MPIIFaceGaze preprocessor, and resume."""

    def test_colab_complete_notebook_has_all_19_valid_python_cells(self) -> None:
        nb_path = Path("notebooks/ARGUS_GazeNet_Colab_Complete.ipynb")
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)

        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 19)
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            self.assertIn(f"CELL {idx}:", src)
            self.assertNotIn("/home/dipesh", src)
            ast.parse(src)

    def test_portable_colab_zip_extracts_cleanly_and_passes_isolated_smoke_test(self) -> None:
        zip_path = Path("exports/ARGUS_GazeNet_Colab.zip")
        self.assertTrue(zip_path.is_file())

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            for name in names:
                self.assertFalse(name.startswith("/"))
                self.assertNotIn(".venv", name)
                self.assertNotIn("__pycache__", name)
                self.assertNotIn("data/", name)
                self.assertNotIn("models/", name)
                self.assertNotIn("hand", name)
                raw = zf.read(name).decode("utf-8", errors="ignore")
                self.assertNotIn("/home/dipesh", raw)

            with tempfile.TemporaryDirectory() as tmpdir:
                extract_dir = Path(tmpdir)
                zf.extractall(extract_dir)
                smoke_out = extract_dir / "smoke.json"
                proc = subprocess.run(
                    [sys.executable, "scripts/train_gazenet.py", "--smoke-test", "--smoke-report", str(smoke_out)],
                    cwd=extract_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                rep = json.loads(smoke_out.read_text(encoding="utf-8"))
                self.assertEqual(rep["training_smoke"]["parameters"]["total_params"], 97146)

    def test_mpiifacegaze_preprocessor_rejects_invalid_and_splits_by_participant(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "MPIIFaceGaze"
            for pid in ("p00", "p01", "p02", "p03"):
                pdir = root / pid
                day_dir = pdir / "day01"
                day_dir.mkdir(parents=True, exist_ok=True)
                lines = []
                for idx in range(3):
                    img_name = f"day01/000{idx}.jpg"
                    img = np.full((360, 640, 3), 120, dtype=np.uint8)
                    cv2.imwrite(str(pdir / img_name), img)
                    # Valid 28-column line: right eye (200..260, 150), left eye (380..440, 150)
                    cols = [
                        img_name, "640", "360",
                        "200", "150", "260", "150",
                        "380", "150", "440", "150",
                        "270", "250", "370", "250",
                        "0.05", "-0.02", "0.01", "0.0", "0.0", "500.0",
                        "0.0", "0.0", "500.0",
                        f"{(idx - 1) * 40.0}", "10.0", "0.0",
                        "left",
                    ]
                    lines.append(" ".join(cols))
                # Add one invalid tiny-eye row & one missing-image row to test rejection
                lines.append("day01/0000.jpg 640 360 200 150 202 150 380 150 382 150 270 250 370 250 0 0 0 0 0 500 0 0 500 0 0 0 left")
                lines.append("day01/missing.jpg 640 360 200 150 260 150 380 150 440 150 270 250 370 250 0 0 0 0 0 500 0 0 500 0 0 0 left")
                (pdir / f"{pid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

            out_npz = Path(tmpdir) / "mpii.npz"
            stats_json = Path(tmpdir) / "stats.json"
            vis_png = Path(tmpdir) / "vis.png"
            stats = preprocess_mpiifacegaze_to_npz(
                root, out_npz, stats_out=stats_json, vis_out=vis_png, seed=42
            )
            self.assertEqual(stats["accepted_samples"], 12)
            self.assertEqual(stats["rejected_counts"]["invalid_eye_crop"], 4)
            self.assertEqual(stats["rejected_counts"]["missing_or_corrupt_image"], 4)
            self.assertTrue(out_npz.is_file())
            self.assertTrue(stats_json.is_file())
            self.assertTrue(vis_png.is_file())

            npz = np.load(out_npz, allow_pickle=False)
            self.assertEqual(npz["left_eye_train"].shape[1:], (EYE_CROP_HEIGHT, EYE_CROP_WIDTH, 3))
            self.assertEqual(npz["face_geom_train"].shape[1:], (FACE_GEOM_DIM,))
            self.assertTrue(stats["participant_split_verification"]["disjoint"])
            self.assertIn("yaw_deg_mean", stats["gaze_label_distribution"])
            self.assertIn("mean_laplacian_sharpness", stats["eye_crop_quality"])

            # Verify nested Data/pXX/ structure (as inside genuine MPIIFaceGaze.zip) also resolves
            nested_root = Path(tmpdir) / "ExtractedZip"
            (nested_root / "__MACOSX" / "Data").mkdir(parents=True, exist_ok=True)
            nested_data = nested_root / "Data"
            root.rename(nested_data)
            info = MPIIFaceGazeAdapter().inspect_root(nested_root)
            self.assertTrue(info["present"])
            self.assertEqual(info["participant_count"], 4)
            nested_stats = preprocess_mpiifacegaze_to_npz(
                nested_root, Path(tmpdir) / "mpii_nested.npz", seed=42
            )
            self.assertEqual(nested_stats["accepted_samples"], 12)

    def test_checkpoint_resume_per_participant_eval_and_candidate_selection(self) -> None:
        rng = np.random.default_rng(9)
        le = rng.integers(0, 255, size=(12, 64, 96, 3), dtype=np.uint8)
        re = rng.integers(0, 255, size=(12, 64, 96, 3), dtype=np.uint8)
        fg = rng.normal(0.0, 0.1, size=(12, 8)).astype(np.float32)
        yp = rng.uniform(-0.2, 0.2, size=(12, 2)).astype(np.float32)
        pids = ["p00"] * 6 + ["p01"] * 6
        ds = InMemoryGazeDataset(le, re, fg, yp, participant_ids=pids, augment=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            r1 = train_gazenet(
                ds, ds, output_dir=out_dir, config=GazeTrainingConfig(epochs=1, batch_size=4, patience=3)
            )
            self.assertEqual(r1["epochs_ran"], 1)
            r2 = train_gazenet(
                ds, ds, output_dir=out_dir, config=GazeTrainingConfig(epochs=2, batch_size=4, patience=3), resume=True
            )
            self.assertEqual(r2["resumed_from_epoch"], 1)
            self.assertEqual(r2["epochs_ran"], 2)

            from src.gaze.gaze_net import load_gazenet_checkpoint
            model, _ = load_gazenet_checkpoint(Path(r2["best_checkpoint"]))
            ev = evaluate_gazenet(model, ds, batch_size=4, return_errors=True)
            self.assertEqual(set(ev["per_participant"].keys()), {"p00", "p01"})
            self.assertEqual(len(ev["errors_deg"]), 12)

            sel = select_best_gazenet_candidate_on_val(
                {
                    "cand_a": {
                        "best_checkpoint": r2["best_checkpoint"],
                        "best_validation_metrics": {"mean_angular_error_deg": 4.2},
                        "cpu_latency_ms": {"avg_ms": 6.0},
                        "parameters": {"total_params": 97146},
                    },
                    "cand_b": {
                        "best_checkpoint": "other.pt",
                        "best_validation_metrics": {"mean_angular_error_deg": 5.5},
                        "cpu_latency_ms": {"avg_ms": 14.0},
                        "parameters": {"total_params": 1000000},
                    },
                }
            )
            self.assertEqual(sel["selected_candidate"], "cand_a")


if __name__ == "__main__":
    unittest.main()
