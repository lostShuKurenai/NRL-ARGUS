"""Regression tests for P22 Public GitHub Release Engineering & Raspberry Pi Portability."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from scripts.setup_models import (
    export_model_bundle,
    import_models_from_source,
    load_model_manifest,
    verify_models,
)
from scripts.stage_public_release import collect_public_release_files, stage_public_release
from src.runtime.paths import get_project_root, resolve_config_path, resolve_model_path
from src.runtime.pi_runtime import list_reach_profiles, load_reach_profile


class TestP22ReleaseEngineering(unittest.TestCase):
    """Covers portable paths, model manifest security, profiles, and public allowlist."""

    def test_portable_paths_resolve_from_arbitrary_cwd(self) -> None:
        root = get_project_root()
        old_cwd = Path.cwd()
        try:
            os.chdir("/tmp")
            cfg = resolve_config_path("configs/argus_reach_profiles.json")
            self.assertEqual(cfg.resolve(), (root / "configs/argus_reach_profiles.json").resolve())
            self.assertTrue(cfg.is_file())

            profiles = list_reach_profiles()
            self.assertIn("pi4_single_device", profiles)
            self.assertIn("pi4_communication_only", profiles)
            self.assertIn("pi4_mobility_sim", profiles)
            comm_pi = load_reach_profile("pi4_communication_only")
            self.assertFalse(comm_pi.physical_motors_enabled)
            self.assertFalse(comm_pi.can_arm_mobility)

            manifest_p = resolve_model_path("models/MODEL_MANIFEST.json")
            self.assertTrue(manifest_p.is_file())
        finally:
            os.chdir(old_cwd)

    def test_setup_models_manifest_and_unsafe_archive_rejection(self) -> None:
        manifest = load_model_manifest()
        ids = {m["model_id"] for m in manifest["models"]}
        self.assertIn("face_landmarker", ids)
        self.assertIn("hand_landmarker", ids)
        self.assertIn("gazenet_ds_cnn_onnx", ids)
        self.assertIn("hand_v2_selected", ids)

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # Clean empty root reports missing required models rather than crashing
            rep_empty = verify_models(repo_root=troot, manifest_path=get_project_root() / "models/MODEL_MANIFEST.json")
            self.assertFalse(rep_empty["all_required_verified"])
            self.assertEqual(set(rep_empty["missing_required"]), {"face_landmarker", "hand_landmarker", "gazenet_ds_cnn_onnx", "hand_v2_selected"})

            # Reject path traversal zip member
            bad_zip = troot / "traversal.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.pt", b"bad")
            with self.assertRaises(ValueError):
                import_models_from_source(bad_zip, repo_root=troot, manifest_path=get_project_root() / "models/MODEL_MANIFEST.json")

            # Export and re-import locally present verified models cleanly (skip when CI lacks binary weights)
            host_rep = verify_models()
            if host_rep["all_required_verified"]:
                bundle = troot / "private_models.tar.gz"
                exp_info = export_model_bundle(bundle)
                self.assertEqual(len(exp_info["included_models"]), 4)
                dest_root = troot / "clean_clone"
                dest_root.mkdir()
                (dest_root / "models").mkdir()
                (dest_root / "models/MODEL_MANIFEST.json").write_text(
                    (get_project_root() / "models/MODEL_MANIFEST.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                imp_info = import_models_from_source(bundle, repo_root=dest_root)
                self.assertEqual(len(imp_info["imported"]), 4)
                rep_clean = verify_models(repo_root=dest_root)
                self.assertTrue(rep_clean["all_required_verified"])

    def test_no_hardcoded_developer_home_paths_or_unsafe_pi_flags(self) -> None:
        root = get_project_root()
        for folder in ("src", "scripts", "configs"):
            for p in (root / folder).rglob("*"):
                if p.is_file() and p.suffix in (".py", ".sh", ".json"):
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("/home/dipesh", raw, f"Hardcoded user path in {p}")

        installer_lines = [
            ln for ln in (root / "scripts/install_raspberry_pi.sh").read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("#")
        ]
        installer_code = "\n".join(installer_lines)
        self.assertNotIn("sudo pip", installer_code)
        self.assertNotIn("--break-system-packages", installer_code)
        self.assertIn("scripts/launch_argus.sh", installer_code)

    def test_public_release_allowlist_excludes_private_and_binary_artifacts(self) -> None:
        rels = [p.as_posix() for p in collect_public_release_files()]
        self.assertIn("README.md", rels)
        self.assertIn("SECURITY.md", rels)
        self.assertIn("models/MODEL_MANIFEST.json", rels)
        self.assertIn("scripts/setup_models.py", rels)
        self.assertIn(".github/workflows/ci.yml", rels)

        for rel in rels:
            self.assertFalse(rel.startswith(".venv"), f"Excluded venv leaked: {rel}")
            self.assertFalse(rel.startswith("data/"), f"Excluded data leaked: {rel}")
            self.assertFalse(rel.startswith("backup/"), f"Excluded backup leaked: {rel}")
            self.assertFalse(rel.endswith((".pt", ".onnx", ".task", ".npz", ".db")), f"Binary/DB leaked: {rel}")

        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "staged"
            metrics = stage_public_release(staged, overwrite=True)
            self.assertGreater(metrics["file_count"], 50)
            self.assertLess(metrics["total_mb"], 25.0)
            # Headless smoke verification runs cleanly inside the clean staged directory
            proc = subprocess.run(
                [sys.executable, "scripts/setup_models.py", "--check", "--json"],
                cwd=str(staged),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertFalse(parsed["verification"]["all_required_verified"])


if __name__ == "__main__":
    unittest.main()
