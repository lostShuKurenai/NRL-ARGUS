"""Coherent single entrypoint launcher for NRL_ARGUS (desktop & Raspberry Pi profiles)."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.app_state import AppMode
from src.runtime.core_runtime import (
    compute_workload_policy,
    configure_structured_logging,
    read_cpu_temperature_c,
    validate_all_artifacts,
)
from src.runtime.pi_runtime import configure_bounded_cpu_threads, list_reach_profiles

LAUNCHER_MODES: Dict[str, Dict[str, Any]] = {
    "assist": {
        "script": "scripts/run_argus.py",
        "description": "ARGUS Assist patient communication + unified eye/hand platform",
        "default_args_desktop": ["--mode", "communication"],
        "default_args_pi": ["--mode", "communication", "--communication-only"],
        "app_mode": AppMode.COMMUNICATION,
    },
    "mobility": {
        "script": "scripts/run_simulator.py",
        "description": "ARGUS Simulator V2 (hand-only mobility & safety obstacle simulator, STOP physical)",
        "default_args_desktop": ["--mode", "ai"],
        "default_args_pi": ["--mode", "ai"],
        "app_mode": AppMode.MOBILITY_SIM,
    },
    "care": {
        "script": "scripts/run_dashboard.py",
        "description": "ARGUS Care caregiver localhost/LAN dashboard & PWA telemetry server",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.COMMUNICATION,
    },
    "watch": {
        "script": "scripts/run_watch_replay.py",
        "description": "ARGUS Watch experimental safety monitoring replay/evaluation (non-diagnostic)",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "companion": {
        "script": "scripts/run_companion.py",
        "description": "ARGUS Companion virtual robot interface (physical motors disabled)",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.COMMUNICATION,
    },
    "gui": {
        "script": "scripts/run_argus_launcher.py",
        "description": "Optional Tkinter master graphical launcher for ARGUS Reach",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "eye-lab": {
        "script": "scripts/run_eye_diagnostic.py",
        "description": "Eye tracking diagnostic, Vision V2 quality inspection & calibration verification",
        "default_args_desktop": [],
        "default_args_pi": ["--gaze-backend", "geometric"],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "hand-lab": {
        "script": "scripts/run_hand_recognition.py",
        "description": "Hand gesture recognition diagnostic lab (physical motors disabled)",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "collect-eye": {
        "script": "scripts/collect_personalized_gaze.py",
        "description": "Personalized 9-point gaze calibration & user sample collector",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "diagnostics": {
        "script": None,
        "description": "Comprehensive core runtime health, calibration registry & Pi readiness check",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "config": {
        "script": None,
        "description": "Inspect active desktop/pi workload policy and calibration registry entries",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
    "demo": {
        "script": "main.py",
        "description": "Non-destructive offline multimodal safety & dry-run verification demo",
        "default_args_desktop": [],
        "default_args_pi": [],
        "app_mode": AppMode.DIAGNOSTICS,
    },
}


def build_subcommand_argv(
    mode: str,
    *,
    profile: str = "desktop",
    extra_args: Optional[Sequence[str]] = None,
    python_exe: Optional[str] = None,
) -> List[str]:
    """Construct exact subprocess argv for an external script mode without executing it."""
    if mode not in LAUNCHER_MODES:
        raise KeyError(f"Unsupported launcher mode: {mode}")
    spec = LAUNCHER_MODES[mode]
    if spec["script"] is None:
        raise ValueError(f"Mode '{mode}' executes in-process rather than via subprocess")
    prof = "pi" if str(profile).strip().lower() == "pi" else "desktop"
    base_args = list(spec["default_args_pi"] if prof == "pi" else spec["default_args_desktop"])
    py = python_exe or sys.executable
    argv = [py, str(PROJECT_ROOT / str(spec["script"]))] + base_args
    if extra_args:
        argv.extend(str(a) for a in extra_args)
    return argv


def run_inprocess_diagnostics(*, profile: str = "desktop", headless: bool = True) -> Dict[str, Any]:
    """Execute hardened startup health, calibration registry, and workload policy validation."""
    from src.gaze.calibration_registry import CalibrationRegistry
    from src.runtime.pi_runtime import PiDeploymentConfig

    prof = "pi" if str(profile).strip().lower() == "pi" else "desktop"
    policy = compute_workload_policy(AppMode.DIAGNOSTICS, profile=prof)
    configure_bounded_cpu_threads(policy.num_threads)

    pi_cfg = PiDeploymentConfig.from_json(PROJECT_ROOT / "configs/pi4_deployment.json")
    artifacts = validate_all_artifacts(
        hand_checkpoint=pi_cfg.hand_model_path,
        hand_landmarker=pi_cfg.hand_landmarker_path,
        face_landmarker=pi_cfg.face_landmarker_path,
        gaze_calibration=pi_cfg.gaze_calibration_path,
        pi_config=PROJECT_ROOT / "configs/pi4_deployment.json",
    )
    registry = CalibrationRegistry()
    registry_entries = registry.list_profiles()

    return {
        "launcher_profile": prof,
        "headless": bool(headless),
        "cpu_temp_c": read_cpu_temperature_c(),
        "workload_policy": policy.to_dict(),
        "artifact_health": artifacts,
        "calibration_registry_count": len(registry_entries),
        "physical_motor_invariant": "STOP",
    }


def run_config_inspection(*, profile: str = "desktop") -> Dict[str, Any]:
    prof = "pi" if str(profile).strip().lower() == "pi" else "desktop"
    policies = {
        mode.value: compute_workload_policy(mode, profile=prof).to_dict()
        for mode in (AppMode.COMMUNICATION, AppMode.MOBILITY_SIM, AppMode.DIAGNOSTICS)
    }
    return {
        "profile": prof,
        "supported_modes": list(LAUNCHER_MODES.keys()),
        "reach_profiles": {k: v.to_dict() for k, v in list_reach_profiles().items()},
        "workload_policies": policies,
        "physical_motor_invariant": "STOP",
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        head, tail = raw[:sep], raw[sep + 1 :]
    else:
        head, tail = raw, []

    parser = argparse.ArgumentParser(
        description="NRL_ARGUS Unified Assistive Platform Launcher (Physical Motor Always STOP)"
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="assist",
        choices=tuple(LAUNCHER_MODES.keys()),
        help="Subsystem to launch (default: assist)",
    )
    parser.add_argument("--profile", choices=("desktop", "pi"), default="desktop")
    parser.add_argument("--headless", action="store_true", help="Headless execution when supported")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command/config without launching")
    parser.add_argument("--list-modes", action="store_true", help="List available launcher modes and exit")
    args, unknown = parser.parse_known_args(head)
    args.extra = list(unknown) + tail
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_structured_logging()
    args = parse_args(argv)
    if args.list_modes:
        print(
            json.dumps(
                {k: {"description": v["description"], "script": v["script"]} for k, v in LAUNCHER_MODES.items()},
                indent=2,
            )
        )
        return 0

    spec = LAUNCHER_MODES[args.mode]
    policy = compute_workload_policy(spec["app_mode"], profile=args.profile)
    configure_bounded_cpu_threads(policy.num_threads)

    if args.mode == "diagnostics":
        print(json.dumps(run_inprocess_diagnostics(profile=args.profile, headless=args.headless), indent=2))
        return 0
    if args.mode == "config":
        print(json.dumps(run_config_inspection(profile=args.profile), indent=2))
        return 0

    extra = [x for x in args.extra if x != "--"]
    if args.headless and args.mode in ("assist", "eye-lab", "collect-eye") and "--headless" not in extra:
        extra.append("--headless")
    cmd = build_subcommand_argv(args.mode, profile=args.profile, extra_args=extra)
    if args.dry_run:
        print(json.dumps({"profile": args.profile, "policy": policy.to_dict(), "argv": cmd}, indent=2))
        return 0

    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
