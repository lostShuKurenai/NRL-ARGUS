"""Optional lightweight Tkinter graphical launcher for ARGUS Reach (Physical Motors: STOP)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.hand.model import DEFAULT_V2_SELECTED_CHECKPOINT_PATH
from src.runtime.core_runtime import validate_all_artifacts
from src.runtime.pi_runtime import DEFAULT_PI_CONFIG_PATH, PiDeploymentConfig, list_reach_profiles


@dataclass(frozen=True)
class LauncherCardSpec:
    """Typed specification for a graphical launcher module card."""

    card_id: str
    title: str
    subtitle: str
    uses_webcam: bool
    experimental: bool
    safety_note: str
    command_args: tuple[str, ...]
    cwd_relative: bool = True


LAUNCHER_CARDS: tuple[LauncherCardSpec, ...] = (
    LauncherCardSpec(
        card_id="assist",
        title="ARGUS Assist",
        subtitle="Patient Gaze/Mouse Communication + Care",
        uses_webcam=True,
        experimental=False,
        safety_note="Gaze for communication only; mobility stays isolated & disarmed.",
        command_args=(
            "scripts/run_argus.py",
            "--reach-profile",
            "desktop_integrated_webcam",
            "--gaze-backend",
            "gazenet_ds_cnn_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
            "--layout",
            "paginated9",
        ),
    ),
    LauncherCardSpec(
        card_id="drive",
        title="ARGUS Drive (Sim)",
        subtitle="Hand-Only Wheelchair Simulator",
        uses_webcam=True,
        experimental=False,
        safety_note="Physical motors ALWAYS STOP. Starts DISARMED; never auto-arms.",
        command_args=(
            "scripts/run_hand_simulator_live.py",
            "--mode",
            "ai",
            "--checkpoint",
            "models/hand_v2/hand_mlp_v2_selected.pt",
        ),
    ),
    LauncherCardSpec(
        card_id="care",
        title="ARGUS Care",
        subtitle="Caregiver Smartphone Web Dashboard",
        uses_webcam=False,
        experimental=False,
        safety_note="LAN auth & SQLite persistence; remote motor endpoints disabled.",
        command_args=("scripts/run_dashboard.py",),
    ),
    LauncherCardSpec(
        card_id="watch",
        title="ARGUS Watch",
        subtitle="Safety Monitoring Replay (SIMULATED / RECORDED)",
        uses_webcam=False,
        experimental=True,
        safety_note="EXPERIMENTAL, NOT MEDICAL DIAGNOSIS. Replay / recorded evaluation only.",
        command_args=("scripts/run_watch_replay.py",),
    ),
    LauncherCardSpec(
        card_id="companion",
        title="ARGUS Companion",
        subtitle="Virtual Companion Robot Interface",
        uses_webcam=False,
        experimental=True,
        safety_note="Virtual bedside face/voice feedback only (ESP32 HW disabled).",
        command_args=("scripts/run_companion.py", "--dashboard-url", "http://127.0.0.1:8765", "--tts"),
    ),
    LauncherCardSpec(
        card_id="eye_lab",
        title="Eye & Gaze Lab",
        subtitle="16-Pt Calibration & Vision Diagnostics",
        uses_webcam=True,
        experimental=False,
        safety_note="Inspect raw/smoothed gaze & collect fresh Screen V4 calibrations.",
        command_args=(
            "scripts/run_eye_diagnostic.py",
            "--gaze-backend",
            "gazenet_ds_cnn_onnx",
            "--threads",
            "2",
            "--calib-points",
            "16",
        ),
    ),
    LauncherCardSpec(
        card_id="health",
        title="Link & Health",
        subtitle="Model Registry, Pi Bundle & System Diagnostics",
        uses_webcam=False,
        experimental=False,
        safety_note="Checks DS-CNN ONNX, Hand V2, RAM/CPU, and profile configuration.",
        command_args=("scripts/run_p20_platform.py", "health"),
    ),
    LauncherCardSpec(
        card_id="demo",
        title="Simulated Demo",
        subtitle="Automated 5-Scenario System Walkthrough",
        uses_webcam=False,
        experimental=True,
        safety_note="Deterministic simulated demo verifying STOP invariant & locks.",
        command_args=("scripts/run_p20_platform.py", "demo"),
    ),
    LauncherCardSpec(
        card_id="tests",
        title="System Validation",
        subtitle="Compile + Full Automated Unittest Suite",
        uses_webcam=False,
        experimental=False,
        safety_note="Runs full Python test suite verification.",
        command_args=("-m", "unittest", "discover", "-s", "tests", "-v"),
    ),
)


def probe_launcher_readiness(repo_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Inspect model integrity, calibration registry, profiles, and camera node presence."""
    root = Path(repo_root)
    pi_cfg = PiDeploymentConfig.from_json(root / DEFAULT_PI_CONFIG_PATH) if (root / DEFAULT_PI_CONFIG_PATH).is_file() else PiDeploymentConfig()
    artifacts = validate_all_artifacts(
        hand_checkpoint=root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH,
        hand_landmarker=root / pi_cfg.hand_landmarker_path,
        face_landmarker=root / pi_cfg.face_landmarker_path,
        gaze_calibration=root / pi_cfg.gaze_calibration_path,
        pi_config=root / DEFAULT_PI_CONFIG_PATH,
    )
    registry = GazeModelRegistry()
    reg_audit = registry.audit_all()
    dscnn_path = root / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
    hand_v2_path = root / DEFAULT_V2_SELECTED_CHECKPOINT_PATH
    profiles = list_reach_profiles() if (root / "configs/argus_reach_profiles.json").is_file() else {}
    video_nodes = [p.name for p in sorted(Path("/dev").glob("video*"))] if Path("/dev").is_dir() else []

    card_scripts_ok: Dict[str, bool] = {}
    for card in LAUNCHER_CARDS:
        first_arg = card.command_args[0]
        if first_arg.startswith("-"):
            card_scripts_ok[card.card_id] = True
        else:
            card_scripts_ok[card.card_id] = (root / first_arg).is_file()

    return {
        "python_exe": sys.executable,
        "physical_motor_invariant": "STOP",
        "auto_arm_mobility": False,
        "hand_v2_ready": hand_v2_path.is_file(),
        "hand_v2_sha256": compute_file_sha256(hand_v2_path) if hand_v2_path.is_file() else None,
        "dscnn_onnx_ready": dscnn_path.is_file(),
        "dscnn_onnx_sha256": compute_file_sha256(dscnn_path) if dscnn_path.is_file() else None,
        "gaze_registry_ready_count": int(reg_audit.get("ready_count", 0)),
        "gaze_registry_total": int(reg_audit.get("total_models", 0)),
        "reach_profiles_count": len(profiles),
        "camera_devices": video_nodes,
        "camera_present": len(video_nodes) > 0,
        "artifact_health": artifacts,
        "card_scripts_ok": card_scripts_ok,
    }


def resolve_card_argv(card_id: str, *, python_exe: Optional[str] = None) -> List[str]:
    """Build exact subprocess argv for a launcher card without auto-arming mobility."""
    spec = next((c for c in LAUNCHER_CARDS if c.card_id == card_id), None)
    if spec is None:
        raise KeyError(f"Unknown launcher card: {card_id!r}")
    py = python_exe or sys.executable
    return [py] + list(spec.command_args)


class LauncherProcessManager:
    """Manages child subprocesses with webcam mutual-exclusion conflict prevention."""

    def __init__(self, *, repo_root: Path = PROJECT_ROOT, python_exe: Optional[str] = None) -> None:
        self.repo_root = Path(repo_root)
        self.python_exe = python_exe or sys.executable
        self._processes: Dict[str, subprocess.Popen[bytes]] = {}
        self._specs: Dict[str, LauncherCardSpec] = {c.card_id: c for c in LAUNCHER_CARDS}

    def refresh_exited(self) -> List[str]:
        """Reap finished child processes and return newly exited card IDs."""
        done: List[str] = []
        for cid, proc in list(self._processes.items()):
            if proc.poll() is not None:
                done.append(cid)
                del self._processes[cid]
        return done

    def active_webcam_card(self) -> Optional[str]:
        self.refresh_exited()
        for cid in self._processes:
            if self._specs[cid].uses_webcam:
                return cid
        return None

    def check_launch_allowed(self, card_id: str) -> tuple[bool, str]:
        """Enforce single-process per card and single exclusive webcam consumer."""
        self.refresh_exited()
        if card_id not in self._specs:
            return False, f"Unknown module card: {card_id}"
        if card_id in self._processes:
            return False, f"{self._specs[card_id].title} is already running."
        spec = self._specs[card_id]
        if spec.uses_webcam:
            blocker = self.active_webcam_card()
            if blocker is not None:
                return False, (
                    f"Webcam in use by {self._specs[blocker].title}. "
                    "Stop it first to prevent conflicting V4L2 camera access."
                )
        return True, "ok"

    def start(self, card_id: str) -> tuple[bool, str]:
        ok, reason = self.check_launch_allowed(card_id)
        if not ok:
            return False, reason
        argv = resolve_card_argv(card_id, python_exe=self.python_exe)
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "xcb")
        proc = subprocess.Popen(argv, cwd=str(self.repo_root), env=env)
        self._processes[card_id] = proc
        return True, f"Started {self._specs[card_id].title} (PID {proc.pid})"

    def stop(self, card_id: str) -> tuple[bool, str]:
        proc = self._processes.get(card_id)
        if proc is None:
            return False, f"{card_id} is not running."
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        self._processes.pop(card_id, None)
        return True, f"Stopped {self._specs[card_id].title}"

    def stop_all(self) -> None:
        for cid in list(self._processes.keys()):
            self.stop(cid)


def launch_tk_gui(readiness: Dict[str, Any], manager: LauncherProcessManager) -> int:
    """Open lightweight Tkinter 3x3 graphical launcher window."""
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("ARGUS Reach — Master Graphical Launcher (Physical Motors: STOP)")
    root.geometry("1040x700")
    root.configure(bg="#0f172a")

    hdr = tk.Frame(root, bg="#1e293b", padx=14, pady=10)
    hdr.pack(fill="x")
    tk.Label(
        hdr,
        text="ARGUS Reach Master Launcher  |  Physical Motor Output: STOP (DISABLED)",
        font=("Sans", 13, "bold"),
        fg="#38bdf8",
        bg="#1e293b",
    ).pack(anchor="w")

    cam_txt = (
        f"Webcam(s): {', '.join(readiness['camera_devices'])}"
        if readiness["camera_present"]
        else "Webcam: NONE detected (Offline/Mock only)"
    )
    model_txt = (
        f"Hand V2: {'OK' if readiness['hand_v2_ready'] else 'MISSING'}  |  "
        f"DS-CNN Gaze: {'OK' if readiness['dscnn_onnx_ready'] else 'MISSING'}  |  "
        f"Registry: {readiness['gaze_registry_ready_count']}/{readiness['gaze_registry_total']}  |  {cam_txt}"
    )
    tk.Label(hdr, text=model_txt, font=("Sans", 10), fg="#e2e8f0", bg="#1e293b").pack(anchor="w", pady=(4, 0))

    status_var = tk.StringVar(value="Ready. Mobility NEVER auto-arms. Terminal fallback: bash scripts/launch_argus.sh")
    status_lbl = tk.Label(root, textvariable=status_var, font=("Sans", 10), fg="#86efac", bg="#0f172a", padx=14, pady=6)
    status_lbl.pack(fill="x", anchor="w")

    grid_frame = tk.Frame(root, bg="#0f172a", padx=12, pady=8)
    grid_frame.pack(fill="both", expand=True)
    for c in range(3):
        grid_frame.columnconfigure(c, weight=1)
    for r in range(3):
        grid_frame.rowconfigure(r, weight=1)

    state_labels: Dict[str, tk.Label] = {}
    start_btns: Dict[str, tk.Button] = {}
    stop_btns: Dict[str, tk.Button] = {}

    def refresh_ui() -> None:
        exited = manager.refresh_exited()
        if exited:
            status_var.set(f"Process finished: {', '.join(exited)}")
        for card in LAUNCHER_CARDS:
            running = card.card_id in manager._processes
            state_labels[card.card_id].configure(
                text=("RUNNING" if running else "STOPPED"),
                fg=("#4ade80" if running else "#94a3b8"),
            )
            start_btns[card.card_id].configure(state=("disabled" if running else "normal"))
            stop_btns[card.card_id].configure(state=("normal" if running else "disabled"))
        root.after(500, refresh_ui)

    def on_start(cid: str) -> None:
        ok, msg = manager.start(cid)
        if not ok:
            status_var.set(f"Blocked: {msg}")
            messagebox.showwarning("Launch Blocked", msg)
        else:
            status_var.set(msg)
        refresh_ui()

    def on_stop(cid: str) -> None:
        _, msg = manager.stop(cid)
        status_var.set(msg)
        refresh_ui()

    for idx, card in enumerate(LAUNCHER_CARDS):
        r, c = idx // 3, idx % 3
        frame = tk.Frame(grid_frame, bg="#1e293b", bd=2, relief="groove", padx=10, pady=8)
        frame.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)

        badges = []
        if card.uses_webcam:
            badges.append("WEBCAM")
        if card.experimental:
            badges.append("EXPERIMENTAL")
        if not readiness["card_scripts_ok"].get(card.card_id, False):
            badges.append("MISSING_SCRIPT")
        badge_str = " | ".join(badges) if badges else "READY"

        tk.Label(frame, text=card.title, font=("Sans", 12, "bold"), fg="#f8fafc", bg="#1e293b").pack(anchor="w")
        tk.Label(frame, text=card.subtitle, font=("Sans", 9), fg="#cbd5e1", bg="#1e293b", wraplength=290, justify="left").pack(anchor="w")
        tk.Label(
            frame,
            text=badge_str,
            font=("Sans", 8, "bold"),
            fg=("#fbbf24" if card.experimental else ("#38bdf8" if card.uses_webcam else "#a7f3d0")),
            bg="#1e293b",
        ).pack(anchor="w", pady=(4, 2))
        tk.Label(frame, text=card.safety_note, font=("Sans", 8), fg="#94a3b8", bg="#1e293b", wraplength=290, justify="left").pack(anchor="w")

        btn_row = tk.Frame(frame, bg="#1e293b")
        btn_row.pack(fill="x", side="bottom", pady=(6, 0))
        st_lbl = tk.Label(btn_row, text="STOPPED", font=("Sans", 9, "bold"), fg="#94a3b8", bg="#1e293b")
        st_lbl.pack(side="left")
        b_stop = tk.Button(btn_row, text="Stop", state="disabled", bg="#991b1b", fg="#ffffff", width=7, command=lambda cid=card.card_id: on_stop(cid))
        b_stop.pack(side="right", padx=(4, 0))
        b_start = tk.Button(btn_row, text="Launch", bg="#0284c7", fg="#ffffff", width=8, command=lambda cid=card.card_id: on_start(cid))
        b_start.pack(side="right")

        state_labels[card.card_id] = st_lbl
        start_btns[card.card_id] = b_start
        stop_btns[card.card_id] = b_stop

    def on_close() -> None:
        manager.stop_all()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(500, refresh_ui)
    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print readiness & launcher card commands without opening GUI")
    args = parser.parse_args(argv)
    readiness = probe_launcher_readiness()
    if args.dry_run:
        cards_out = [
            {
                "card_id": c.card_id,
                "title": c.title,
                "uses_webcam": c.uses_webcam,
                "experimental": c.experimental,
                "script_ok": readiness["card_scripts_ok"].get(c.card_id, False),
                "argv": resolve_card_argv(c.card_id),
            }
            for c in LAUNCHER_CARDS
        ]
        print(json.dumps({"readiness": readiness, "cards": cards_out}, indent=2))
        return 0
    manager = LauncherProcessManager()
    return launch_tk_gui(readiness, manager)


if __name__ == "__main__":
    raise SystemExit(main())
