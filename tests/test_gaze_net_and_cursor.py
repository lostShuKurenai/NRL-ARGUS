"""Unit tests for ARGUS-GazeNet, dataset adapters, and 9/16-pt screen calibration."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.gaze.datasets import (
    Gaze360Adapter,
    MPIIFaceGazeAdapter,
    augment_eye_crop_uint8,
    normalize_eth_xgaze_label,
    normalize_gaze360_vector,
    normalize_gazecapture_target,
    normalize_mpiigaze_vector,
    preprocess_eye_crop,
    split_participants_disjoint,
    subsample_pilot_indices,
)
from src.gaze.gaze_net import (
    ARGUSGazeNet,
    ARGUSGazeNetConfig,
    LandmarkGazeMLP,
    angular_error_deg,
    count_parameters,
    load_gazenet_checkpoint,
    save_gazenet_checkpoint,
)
from src.gaze.screen_calibration import (
    INDEPENDENT_VALIDATION_TARGETS,
    NINE_POINT_SCREEN_TARGETS,
    SIXTEEN_POINT_SCREEN_TARGETS,
    build_large_communication_tiles,
    compare_screen_calibrators,
)
from src.gaze.training import check_onnx_export_feasibility, run_gazenet_preprocessing_smoke_test


class TestARGUSGazeNetAndAdapters(unittest.TestCase):
    """Covers ARGUS-GazeNet architecture, adapters, coordinate normalization, and splits."""

    def test_gazenet_forward_params_and_checkpoint_roundtrip(self) -> None:
        model = ARGUSGazeNet(ARGUSGazeNetConfig(backbone="ds_cnn")).eval()
        params = count_parameters(model)
        self.assertEqual(params["total_params"], 97146)

        le = torch.randn(2, 3, 64, 96)
        re = torch.randn(2, 3, 64, 96)
        fg = torch.randn(2, 8)
        out = model(le, re, fg)
        self.assertEqual(out.shape, (2, 2))

        lm_mlp = LandmarkGazeMLP(input_dim=8)
        self.assertEqual(lm_mlp(fg).shape, (2, 2))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "gazenet.pt"
            save_gazenet_checkpoint(ckpt, model=model, epoch=1)
            loaded, _ = load_gazenet_checkpoint(ckpt)
            out2 = loaded(le, re, fg)
            torch.testing.assert_close(out, out2)

        onnx_info = check_onnx_export_feasibility(model)
        self.assertTrue(onnx_info.get("feasible", onnx_info.get("export_succeeded", False)))

    def test_coordinate_normalizers_and_dataset_adapters(self) -> None:
        # ETH-XGaze [pitch, yaw] -> [yaw, pitch]
        yaw, pitch = normalize_eth_xgaze_label([0.1, -0.2])
        self.assertAlmostEqual(yaw, -0.2)
        self.assertAlmostEqual(pitch, 0.1)

        # Straight at camera [0, 0, -1] -> (0, 0)
        y_m, p_m = normalize_mpiigaze_vector([0.0, 0.0, -1.0])
        self.assertAlmostEqual(y_m, 0.0, places=5)
        self.assertAlmostEqual(p_m, 0.0, places=5)

        y_g, p_g = normalize_gaze360_vector([0.0, 0.0, -1.0])
        self.assertAlmostEqual(y_g, 0.0, places=5)
        self.assertAlmostEqual(p_g, 0.0, places=5)
        self.assertTrue(Gaze360Adapter.is_frontal_webcam_compatible(0.4))
        self.assertFalse(Gaze360Adapter.is_frontal_webcam_compatible(2.2))

        y_gc, p_gc = normalize_gazecapture_target(0.0, 0.0, approx_distance_cm=45.0)
        self.assertAlmostEqual(y_gc, 0.0, places=5)
        self.assertAlmostEqual(p_gc, 0.0, places=5)

        # MPIIFaceGaze annotation line parser
        fields = ["day01/0001.jpg", "640", "360"] + ["10.0"] * 12 + ["0.0"] * 6 + ["0.0", "0.0", "0.0", "0.0", "0.0", "-500.0", "left"]
        parsed = MPIIFaceGazeAdapter.parse_annotation_line(" ".join(fields), "p00")
        self.assertEqual(parsed["participant_id"], "p00")
        self.assertAlmostEqual(parsed["yaw_rad"], 0.0, places=4)

        # Angular error sanity check
        a = torch.tensor([[0.0, 0.0]])
        b = torch.tensor([[math.pi / 2.0, 0.0]])
        self.assertAlmostEqual(float(angular_error_deg(a, a)[0]), 0.0, places=4)
        self.assertAlmostEqual(float(angular_error_deg(a, b)[0]), 90.0, places=3)

    def test_participant_disjoint_splits_preprocessing_and_smoke(self) -> None:
        pids = [f"p{i:02d}" for i in range(10) for _ in range(4)]
        splits = split_participants_disjoint(pids, seed=42)
        self.assertTrue(set(splits["train"]).isdisjoint(splits["val"]))
        self.assertTrue(set(splits["train"]).isdisjoint(splits["test"]))
        self.assertTrue(set(splits["val"]).isdisjoint(splits["test"]))
        self.assertEqual(len(subsample_pilot_indices(list(range(100)), 25)), 25)

        img = np.full((80, 120, 3), 128, dtype=np.uint8)
        aug = augment_eye_crop_uint8(img, np.random.default_rng(1))
        self.assertEqual(aug.shape, img.shape)
        self.assertEqual(aug.dtype, np.uint8)
        tens = preprocess_eye_crop(aug, is_bgr=False)
        self.assertEqual(tens.shape, (3, 64, 96))

        with tempfile.TemporaryDirectory() as tmpdir:
            smoke = run_gazenet_preprocessing_smoke_test(Path(tmpdir))
            self.assertEqual(smoke["preprocessed_tensor_shapes"]["left_eye"], [3, 64, 96])

    def test_screen_calibration_ridge_vs_learned_and_large_target_fallback(self) -> None:
        self.assertEqual(len(NINE_POINT_SCREEN_TARGETS), 9)
        self.assertEqual(len(SIXTEEN_POINT_SCREEN_TARGETS), 16)
        self.assertEqual(len(INDEPENDENT_VALIDATION_TARGETS), 4)
        self.assertEqual(len(build_large_communication_tiles()), 6)

        rng = np.random.default_rng(42)
        # Clean affine ground truth -> continuous cursor mode
        fit_xy = np.array([(x, y) for _, x, y in SIXTEEN_POINT_SCREEN_TARGETS for _ in range(3)], dtype=np.float32)
        fit_yp = np.column_stack(((fit_xy[:, 0] - 0.5) * 0.7, (fit_xy[:, 1] - 0.5) * 0.5)) + rng.normal(0.0, 0.004, size=fit_xy.shape).astype(np.float32)

        val_xy = np.array([(x, y) for _, x, y in INDEPENDENT_VALIDATION_TARGETS for _ in range(4)], dtype=np.float32)
        val_yp = np.column_stack(((val_xy[:, 0] - 0.5) * 0.7, (val_xy[:, 1] - 0.5) * 0.5)) + rng.normal(0.0, 0.004, size=val_xy.shape).astype(np.float32)

        comp_clean = compare_screen_calibrators(fit_yp, fit_xy, val_yp, val_xy)
        self.assertEqual(comp_clean["recommended_mode"], "CONTINUOUS_CURSOR")
        self.assertLess(comp_clean["ridge_metrics"].screen_rmse_norm, 0.04)

        # High-noise validation -> triggers large-target fallback mode safely
        noisy_val_yp = val_yp + rng.normal(0.0, 0.25, size=val_yp.shape).astype(np.float32)
        comp_noisy = compare_screen_calibrators(fit_yp, fit_xy, noisy_val_yp, val_xy)
        self.assertEqual(comp_noisy["recommended_mode"], "LARGE_TARGET_FALLBACK")

    def test_colab_notebook_is_valid_nbformat_json(self) -> None:
        nb_path = Path("notebooks/ARGUS_GazeNet_Training.ipynb")
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)


if __name__ == "__main__":
    unittest.main()
