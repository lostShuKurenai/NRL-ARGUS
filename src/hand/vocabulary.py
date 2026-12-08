"""Gesture vocabulary loader and safety specification validator (P2.2)."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional

from src.control.commands import WheelchairCommand, parse_command
from src.hand.base import HandGestureLabel

DEFAULT_VOCABULARY_PATH = Path("configs/gesture_vocabulary.json")


@dataclass(frozen=True)
class GestureSpecEntry:
    """Validated specification for one gesture label or runtime state."""

    key: str
    label: HandGestureLabel
    command: WheelchairCommand
    trainable: bool
    emergency_stop: bool
    simulation_only: bool
    hardware_allowed: bool


class GestureVocabularySpec:
    """Loads and enforces P2.2 gesture vocabulary and STOP-safety invariants."""

    def __init__(self, raw_spec: Dict[str, Any]) -> None:
        self.schema_version: str = str(raw_spec["schema_version"])
        self.movement_commands_enabled: bool = bool(raw_spec["movement_commands_enabled"])
        self.default_command: WheelchairCommand = parse_command(raw_spec["default_command"])
        if self.default_command != WheelchairCommand.STOP:
            raise ValueError("Vocabulary default_command must always be STOP")

        self.camera_mirrored: bool = bool(raw_spec["camera_mirrored"])
        self.entries: Dict[HandGestureLabel, GestureSpecEntry] = {}

        for key, item in raw_spec["navigation_gestures"].items():
            label = HandGestureLabel(key)
            cmd = parse_command(item["command"])
            entry = GestureSpecEntry(
                key=key,
                label=label,
                command=cmd,
                trainable=bool(item["trainable"]),
                emergency_stop=bool(item.get("emergency_stop", False)),
                simulation_only=bool(item.get("simulation_only", False)),
                hardware_allowed=bool(item.get("hardware_allowed", False)),
            )
            if cmd == WheelchairCommand.BACKWARD and not entry.simulation_only:
                raise ValueError("BACKWARD command must remain simulation_only")
            self.entries[label] = entry

        for key, item in raw_spec["runtime_non_trainable_states"].items():
            label = HandGestureLabel(key)
            cmd = parse_command(item["command"])
            if bool(item["trainable"]):
                raise ValueError(f"Runtime state {key!r} must not be marked trainable")
            if cmd != WheelchairCommand.STOP:
                raise ValueError(f"Runtime state {key!r} must map to STOP")
            self.entries[label] = GestureSpecEntry(
                key=key,
                label=label,
                command=cmd,
                trainable=False,
                emergency_stop=False,
                simulation_only=False,
                hardware_allowed=True,
            )

        comm = raw_spec["communication_mode"]
        if not bool(comm["isolated_from_navigation"]):
            raise ValueError("Communication mode must be isolated from navigation")
        if parse_command(comm["wheelchair_command_during_communication"]) != WheelchairCommand.STOP:
            raise ValueError("Wheelchair must remain STOP during communication mode")
        self.communication_intents: FrozenSet[str] = frozenset(comm["intents"])

    @property
    def trainable_labels(self) -> FrozenSet[HandGestureLabel]:
        return frozenset(lbl for lbl, e in self.entries.items() if e.trainable)

    def resolve_command(self, gesture: Optional[HandGestureLabel]) -> WheelchairCommand:
        """Resolve a gesture label to a command, always returning STOP when disabled."""
        if not self.movement_commands_enabled:
            return WheelchairCommand.STOP
        if gesture is None or gesture not in self.entries:
            return WheelchairCommand.STOP
        return self.entries[gesture].command


def load_gesture_vocabulary(path: Path = DEFAULT_VOCABULARY_PATH) -> GestureVocabularySpec:
    """Load and validate configs/gesture_vocabulary.json."""
    from src.runtime.paths import resolve_config_path

    raw = json.loads(resolve_config_path(path).read_text(encoding="utf-8"))
    return GestureVocabularySpec(raw)
