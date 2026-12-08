"""Portable project-root and configuration/model/data path helpers for NRL_ARGUS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def get_project_root() -> Path:
    """Return the NRL_ARGUS repository root (overridable via ARGUS_PROJECT_ROOT)."""
    override = os.environ.get("ARGUS_PROJECT_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return _REPO_ROOT


def resolve_project_path(
    path: Union[str, Path],
    *,
    env_dir_override: Optional[str] = None,
    prefer_existing_cwd: bool = True,
) -> Path:
    """Resolve a path portably across arbitrary working directories and hosts.

    Resolution order for relative paths:
      1. Optional env dir override (`ARGUS_MODEL_DIR`, `ARGUS_CONFIG_DIR`, etc.) if set.
      2. Existing path relative to current working directory (when `prefer_existing_cwd=True`).
      3. Repository root (`get_project_root() / path`).
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p

    if env_dir_override:
        base = os.environ.get(env_dir_override, "").strip()
        if base:
            base_p = Path(base).expanduser().resolve()
            # Avoid duplicating leading folder like models/ inside ARGUS_MODEL_DIR
            parts = p.parts
            if parts and parts[0].lower() in ("models", "configs", "data", "assets") and len(parts) > 1:
                candidate = base_p / Path(*parts[1:])
                if candidate.exists():
                    return candidate
            candidate = base_p / p
            if candidate.exists():
                return candidate

    if prefer_existing_cwd:
        cwd_candidate = Path.cwd() / p
        if cwd_candidate.exists():
            return cwd_candidate

    return get_project_root() / p


def resolve_model_path(path: Union[str, Path], *, prefer_existing_cwd: bool = True) -> Path:
    """Resolve a model or calibration path portably (honors ARGUS_MODEL_DIR)."""
    return resolve_project_path(
        path,
        env_dir_override="ARGUS_MODEL_DIR",
        prefer_existing_cwd=prefer_existing_cwd,
    )


def resolve_config_path(path: Union[str, Path], *, prefer_existing_cwd: bool = True) -> Path:
    """Resolve a configuration path portably (honors ARGUS_CONFIG_DIR)."""
    return resolve_project_path(
        path,
        env_dir_override="ARGUS_CONFIG_DIR",
        prefer_existing_cwd=prefer_existing_cwd,
    )
