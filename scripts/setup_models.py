"""Reproducible, SHA-256 verified model provisioning CLI for NRL_ARGUS.

Supports:
  - --check: Verify presence, byte size, and SHA-256 of every model in models/MODEL_MANIFEST.json.
  - --download: Download ONLY authorized open-source assets (Apache-2.0 MediaPipe .task models).
  - --export-bundle <path.tar.gz|.zip>: Package private/locally-verified runtime models cleanly for Pi transfer.
  - --from-archive <path.tar.gz|.zip> / --from-dir <dir>: Safely verify & install local model bundles.

Never downloads restricted datasets (e.g. MPIIFaceGaze) or bypasses SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Optional
import urllib.request
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MANIFEST_PATH = Path("models/MODEL_MANIFEST.json")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_manifest(manifest_path: Optional[Path] = None, *, repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    p = Path(manifest_path) if manifest_path is not None else (repo_root / DEFAULT_MANIFEST_PATH)
    if not p.is_absolute():
        p = repo_root / p
    return json.loads(p.read_text(encoding="utf-8"))


def verify_models(
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    include_optional: bool = True,
) -> Dict[str, Any]:
    """Verify every model defined in MODEL_MANIFEST.json against disk size & SHA-256."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    results: List[Dict[str, Any]] = []
    missing_required: List[str] = []
    invalid_hashes: List[str] = []

    for spec in manifest.get("models", []):
        is_req = bool(spec.get("required", False))
        if not include_optional and not is_req:
            continue
        rel = str(spec["relative_path"])
        target = repo_root / rel
        expected_hash = str(spec.get("sha256", "")).lower()
        expected_size = int(spec.get("size_bytes", 0))
        entry_res: Dict[str, Any] = {
            "model_id": spec["model_id"],
            "relative_path": rel,
            "required": is_req,
            "provisioning_method": spec.get("provisioning_method"),
            "license": spec.get("license"),
            "exists": target.is_file(),
            "size_ok": False,
            "hash_ok": False,
            "status": "MISSING",
        }
        if target.is_file():
            sz = target.stat().st_size
            actual_hash = compute_sha256(target)
            entry_res["actual_size_bytes"] = sz
            entry_res["actual_sha256"] = actual_hash
            entry_res["size_ok"] = (expected_size <= 0) or (sz == expected_size)
            entry_res["hash_ok"] = (not expected_hash) or (actual_hash == expected_hash)
            if entry_res["hash_ok"] and entry_res["size_ok"]:
                entry_res["status"] = "VERIFIED"
            else:
                entry_res["status"] = "HASH_MISMATCH"
                invalid_hashes.append(spec["model_id"])
        else:
            if is_req:
                missing_required.append(spec["model_id"])
            else:
                entry_res["status"] = "OPTIONAL_ABSENT"
        results.append(entry_res)

    return {
        "repo_root": str(repo_root),
        "all_required_verified": (not missing_required) and (not invalid_hashes),
        "missing_required": missing_required,
        "invalid_hashes": invalid_hashes,
        "models": results,
    }


def _safe_extract_member(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or name.startswith("~"):
        raise ValueError(f"Unsafe archive member path rejected: {name!r}")
    return p


def download_authorized_models(
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Download only officially authorized open-source assets (MediaPipe .task)."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    actions: List[Dict[str, Any]] = []
    for spec in manifest.get("models", []):
        if spec.get("provisioning_method") != "authorized_url":
            continue
        url = spec.get("download_url")
        if not url:
            continue
        rel = str(spec["relative_path"])
        dest = repo_root / rel
        expected_hash = str(spec["sha256"]).lower()
        if dest.is_file() and compute_sha256(dest) == expected_hash:
            actions.append({"model_id": spec["model_id"], "status": "ALREADY_VERIFIED", "path": rel})
            continue
        if dry_run:
            actions.append({"model_id": spec["model_id"], "status": "WOULD_DOWNLOAD", "url": url, "path": rel})
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(dest.parent), delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, tmp_path)
            got_hash = compute_sha256(tmp_path)
            if got_hash != expected_hash:
                raise ValueError(
                    f"Downloaded SHA-256 mismatch for {spec['model_id']}: expected {expected_hash}, got {got_hash}"
                )
            os.replace(tmp_path, dest)
            actions.append({"model_id": spec["model_id"], "status": "DOWNLOADED_AND_VERIFIED", "path": rel})
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return {"actions": actions}


def export_model_bundle(
    output_archive: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
    include_optional: bool = False,
) -> Dict[str, Any]:
    """Package locally verified models into a portable archive (.tar.gz or .zip) for private Pi transfer."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    out = Path(output_archive)
    out.parent.mkdir(parents=True, exist_ok=True)
    included: List[str] = []

    files_to_pack: List[Path] = []
    for spec in manifest.get("models", []):
        if not include_optional and not bool(spec.get("required", False)):
            continue
        p = repo_root / str(spec["relative_path"])
        if p.is_file():
            if compute_sha256(p) != str(spec["sha256"]).lower():
                raise ValueError(f"Refusing to pack corrupt/mismatched model: {spec['relative_path']}")
            files_to_pack.append(Path(str(spec["relative_path"])))

    if not files_to_pack:
        raise FileNotFoundError("No verified models found locally to package.")

    manifest_rel = DEFAULT_MANIFEST_PATH
    if out.suffix == ".zip":
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if (repo_root / manifest_rel).is_file():
                zf.write(repo_root / manifest_rel, arcname=str(manifest_rel))
            for rel_p in files_to_pack:
                zf.write(repo_root / rel_p, arcname=str(rel_p))
                included.append(str(rel_p))
    else:
        with tarfile.open(out, "w:gz") as tf:
            if (repo_root / manifest_rel).is_file():
                tf.add(repo_root / manifest_rel, arcname=str(manifest_rel))
            for rel_p in files_to_pack:
                tf.add(repo_root / rel_p, arcname=str(rel_p))
                included.append(str(rel_p))

    return {
        "archive": str(out),
        "archive_size_bytes": out.stat().st_size,
        "archive_sha256": compute_sha256(out),
        "included_models": included,
    }


def import_models_from_source(
    source_path: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import and SHA-256 verify models from a local directory or archive (.zip / .tar.gz)."""
    manifest = load_model_manifest(manifest_path, repo_root=repo_root)
    spec_by_rel = {str(m["relative_path"]): m for m in manifest.get("models", [])}
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Model source not found: {src}")

    imported: List[str] = []
    if src.is_dir():
        for rel_str, spec in spec_by_rel.items():
            cand = src / rel_str
            if not cand.is_file():
                cand = src / Path(rel_str).name
            if cand.is_file():
                if compute_sha256(cand) != str(spec["sha256"]).lower():
                    raise ValueError(f"SHA-256 mismatch importing {cand} for {rel_str}")
                dest = repo_root / rel_str
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, dest)
                imported.append(rel_str)
        return {"source": str(src), "imported": imported}

    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                safe_p = _safe_extract_member(info.filename)
                norm = safe_p.as_posix()
                if norm not in spec_by_rel:
                    continue
                data = zf.read(info.filename)
                got_hash = hashlib.sha256(data).hexdigest()
                exp_hash = str(spec_by_rel[norm]["sha256"]).lower()
                if got_hash != exp_hash:
                    raise ValueError(f"SHA-256 mismatch in archive for {norm}: got {got_hash}, expected {exp_hash}")
                dest = repo_root / norm
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                imported.append(norm)
        return {"source": str(src), "imported": imported}

    try:
        with tarfile.open(src, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                safe_p = _safe_extract_member(member.name)
                norm = safe_p.as_posix()
                if norm not in spec_by_rel:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                data = fobj.read()
                got_hash = hashlib.sha256(data).hexdigest()
                exp_hash = str(spec_by_rel[norm]["sha256"]).lower()
                if got_hash != exp_hash:
                    raise ValueError(f"SHA-256 mismatch in tar archive for {norm}: got {got_hash}, expected {exp_hash}")
                dest = repo_root / norm
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                imported.append(norm)
        return {"source": str(src), "imported": imported}
    except tarfile.TarError as exc:
        raise ValueError(f"Unsupported or malformed archive {src}: {exc}") from exc


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NRL_ARGUS SHA-256 model provisioning & verification tool")
    parser.add_argument("--check", action="store_true", help="Check installed models against MODEL_MANIFEST.json")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any required model is missing or corrupt")
    parser.add_argument("--download", action="store_true", help="Download authorized Apache-2.0 MediaPipe .task models")
    parser.add_argument("--export-bundle", type=Path, default=None, help="Create portable model transfer bundle (.tar.gz or .zip)")
    parser.add_argument("--from-archive", type=Path, default=None, help="Install & verify models from a .tar.gz/.zip archive")
    parser.add_argument("--from-dir", type=Path, default=None, help="Install & verify models from a local directory")
    parser.add_argument("--include-optional", action="store_true", help="Include optional models when exporting")
    parser.add_argument("--dry-run", action="store_true", help="Preview downloads without writing files")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    out_payload: Dict[str, Any] = {}
    if args.from_archive is not None:
        out_payload["import_archive"] = import_models_from_source(args.from_archive)
    if args.from_dir is not None:
        out_payload["import_dir"] = import_models_from_source(args.from_dir)
    if args.download:
        out_payload["download"] = download_authorized_models(dry_run=bool(args.dry_run))
    if args.export_bundle is not None:
        out_payload["export"] = export_model_bundle(args.export_bundle, include_optional=bool(args.include_optional))

    report = verify_models()
    out_payload["verification"] = report

    if args.json:
        print(json.dumps(out_payload, indent=2))
    else:
        print("NRL_ARGUS Model Provisioning Status:")
        for m in report["models"]:
            req_tag = "REQ" if m["required"] else "OPT"
            print(f"  [{m['status']:15s}] ({req_tag}) {m['model_id']:24s} -> {m['relative_path']}")
        if report["missing_required"]:
            print("\nNext step for missing models:")
            print("  - Open-source Apache-2.0 MediaPipe tasks: python scripts/setup_models.py --download")
            print("  - Non-commercial/private weights (argus_gazenet_best.onnx, hand_mlp_v2_selected.pt):")
            print("      On laptop: python scripts/setup_models.py --export-bundle argus_private_models.tar.gz")
            print("      On Pi/clone: python scripts/setup_models.py --from-archive argus_private_models.tar.gz")

    if args.strict and not report["all_required_verified"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
