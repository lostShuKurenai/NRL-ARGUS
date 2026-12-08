"""Non-root XDG desktop application launcher installer for NRL_ARGUS."""

import argparse
from pathlib import Path
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render_desktop_entry(
    *,
    project_root: Path = PROJECT_ROOT,
    python_path: Optional[Path] = None,
    profile: str = "desktop",
) -> str:
    py = python_path or (project_root / ".venv/bin/python")
    exec_cmd = f"{py} {project_root / 'scripts/argus_launcher.py'} assist --profile {profile}"
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=NRL_ARGUS Assistive Platform\n"
        "Comment=Assistive Eye Communication and Simulated Mobility Platform (Physical Motors STOP)\n"
        f"Path={project_root}\n"
        f"Exec={exec_cmd}\n"
        "Terminal=true\n"
        "Categories=Utility;Accessibility;\n"
        "StartupNotify=true\n"
    )


def install_desktop_entry(
    *,
    output_dir: Optional[Path] = None,
    profile: str = "desktop",
    dry_run: bool = False,
) -> Path:
    target_dir = output_dir or (Path.home() / ".local/share/applications")
    target_file = target_dir / "nrl-argus.desktop"
    content = render_desktop_entry(project_root=PROJECT_ROOT, profile=profile)
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file.write_text(content, encoding="utf-8")
        target_file.chmod(0o755)
    return target_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Install optional non-root XDG desktop entry for NRL_ARGUS")
    parser.add_argument("--profile", choices=("desktop", "pi"), default="desktop")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out = install_desktop_entry(output_dir=args.output_dir, profile=args.profile, dry_run=args.dry_run)
    print(f"Desktop entry {'previewed' if args.dry_run else 'written'}: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
