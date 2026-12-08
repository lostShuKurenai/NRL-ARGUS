"""Unit tests for P13-J: Registry ONNX backend fix, Hybrid ONNX sub-engines, CLI aliases & ARGUS Care telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

from src.gaze import GazeInferenceConfig, GazeInferenceEngine, GazeModelRegistry


class TestP13Milestone5RegistryCLITelemetry(unittest.TestCase):
    def test_model_registry_onnx_runtime_backends_are_model_specific(self) -> None:
        raw = json.loads(Path("configs/gaze_model_registry.json").read_text(encoding="utf-8"))
        by_id = {m["model_id"]: m for m in raw["models"]}
        self.assertEqual(by_id["gazenet_ds_cnn_onnx"]["runtime_backend"], "gazenet_ds_cnn_onnx")
        self.assertEqual(by_id["gazenet_mobilenetv3_onnx"]["runtime_backend"], "gazenet_mobilenetv3_onnx")

        reg = GazeModelRegistry()
        self.assertEqual(reg.get("gazenet_ds_cnn_onnx").runtime_backend, "gazenet_ds_cnn_onnx")
        self.assertEqual(reg.get("gazenet_mobilenetv3_onnx").runtime_backend, "gazenet_mobilenetv3_onnx")

    def test_hybrid_gaze_v2_uses_onnx_subengines_when_preferred(self) -> None:
        eng = GazeInferenceEngine(
            GazeInferenceConfig(backend="hybrid_gaze_v2", hybrid_prefer_onnx=True, cpu_threads=2)
        )
        self.assertTrue(eng.initialize())
        self.assertEqual(eng.active_backend, "hybrid_gaze_v2")
        self.assertTrue(eng.metadata.get("experimental_not_promoted"))
        sub_backends = [sub.active_backend for sub in eng._hybrid_engines.values()]
        self.assertEqual(sub_backends, ["gazenet_ds_cnn_onnx", "gazenet_mobilenetv3_onnx"])

    def test_cli_checkpoint_and_hand_aliases_resolve_cleanly_in_help(self) -> None:
        for script_path, expected_flags in (
            ("scripts/run_argus.py", ("--gazenet-checkpoint", "--checkpoint", "--hand-checkpoint", "--hand-model", "--layout")),
            ("scripts/run_eye_diagnostic.py", ("--checkpoint", "--gazenet-checkpoint")),
            ("scripts/run_hand_simulator_live.py", ("--motion-v4", "--checkpoint", "--hand-model")),
        ):
            proc = subprocess.run([sys.executable, script_path, "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{script_path} --help failed: {proc.stderr}")
            for flag in expected_flags:
                self.assertIn(flag, proc.stdout, f"Missing {flag} in {script_path} --help")


if __name__ == "__main__":
    unittest.main()
