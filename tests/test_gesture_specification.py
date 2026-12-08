"""Automated tests for P2.2 gesture vocabulary specification and STOP invariants."""

import copy
import json
import unittest

from src.control import WheelchairCommand
from src.hand import (
    DEFAULT_VOCABULARY_PATH,
    GestureVocabularySpec,
    HandGestureLabel,
    load_gesture_vocabulary,
)


class TestGestureVocabularySpecification(unittest.TestCase):
    """Validate configs/gesture_vocabulary.json and P2.2 STOP enforcement."""

    def test_load_default_vocabulary_and_p2_2_stop_lock(self) -> None:
        spec = load_gesture_vocabulary(DEFAULT_VOCABULARY_PATH)
        self.assertFalse(spec.movement_commands_enabled)
        self.assertEqual(spec.default_command, WheelchairCommand.STOP)
        self.assertFalse(spec.camera_mirrored)

        # In P2.2, movement commands remain disabled: every gesture resolves to STOP.
        for label in HandGestureLabel:
            self.assertEqual(spec.resolve_command(label), WheelchairCommand.STOP)
        self.assertEqual(spec.resolve_command(None), WheelchairCommand.STOP)

    def test_expected_mappings_and_safety_flags(self) -> None:
        spec = load_gesture_vocabulary(DEFAULT_VOCABULARY_PATH)
        expected_cmds = {
            HandGestureLabel.OPEN_PALM: WheelchairCommand.STOP,
            HandGestureLabel.CLOSED_FIST: WheelchairCommand.STOP,
            HandGestureLabel.POINT_UP: WheelchairCommand.FORWARD,
            HandGestureLabel.POINT_LEFT: WheelchairCommand.LEFT,
            HandGestureLabel.POINT_RIGHT: WheelchairCommand.RIGHT,
            HandGestureLabel.POINT_DOWN: WheelchairCommand.BACKWARD,
            HandGestureLabel.OTHER_HAND: WheelchairCommand.STOP,
            HandGestureLabel.UNKNOWN: WheelchairCommand.STOP,
            HandGestureLabel.NO_HAND: WheelchairCommand.STOP,
        }
        for label, expected_cmd in expected_cmds.items():
            self.assertEqual(spec.entries[label].command, expected_cmd)

        self.assertTrue(spec.entries[HandGestureLabel.CLOSED_FIST].emergency_stop)
        self.assertTrue(spec.entries[HandGestureLabel.POINT_DOWN].simulation_only)
        self.assertFalse(spec.entries[HandGestureLabel.POINT_DOWN].hardware_allowed)

        # UNKNOWN and NO_HAND must never be trainable classes
        self.assertFalse(spec.entries[HandGestureLabel.UNKNOWN].trainable)
        self.assertFalse(spec.entries[HandGestureLabel.NO_HAND].trainable)
        self.assertNotIn(HandGestureLabel.UNKNOWN, spec.trainable_labels)
        self.assertNotIn(HandGestureLabel.NO_HAND, spec.trainable_labels)

        # Separate communication mode intents
        for intent in ("water", "food", "medicine", "assistance"):
            self.assertIn(intent, spec.communication_intents)

    def test_when_movement_enabled_resolves_only_validated_mappings(self) -> None:
        raw = json.loads(DEFAULT_VOCABULARY_PATH.read_text(encoding="utf-8"))
        raw["movement_commands_enabled"] = True
        spec = GestureVocabularySpec(raw)

        self.assertEqual(spec.resolve_command(HandGestureLabel.POINT_UP), WheelchairCommand.FORWARD)
        self.assertEqual(spec.resolve_command(HandGestureLabel.POINT_LEFT), WheelchairCommand.LEFT)
        self.assertEqual(spec.resolve_command(HandGestureLabel.POINT_RIGHT), WheelchairCommand.RIGHT)
        self.assertEqual(spec.resolve_command(HandGestureLabel.POINT_DOWN), WheelchairCommand.BACKWARD)
        self.assertEqual(spec.resolve_command(HandGestureLabel.OPEN_PALM), WheelchairCommand.STOP)
        self.assertEqual(spec.resolve_command(HandGestureLabel.CLOSED_FIST), WheelchairCommand.STOP)
        self.assertEqual(spec.resolve_command(HandGestureLabel.OTHER_HAND), WheelchairCommand.STOP)
        self.assertEqual(spec.resolve_command(HandGestureLabel.UNKNOWN), WheelchairCommand.STOP)
        self.assertEqual(spec.resolve_command(HandGestureLabel.NO_HAND), WheelchairCommand.STOP)

    def test_rejects_unsafe_specification_mutations(self) -> None:
        base_raw = json.loads(DEFAULT_VOCABULARY_PATH.read_text(encoding="utf-8"))

        bad_default = copy.deepcopy(base_raw)
        bad_default["default_command"] = "FORWARD"
        with self.assertRaises(ValueError):
            GestureVocabularySpec(bad_default)

        bad_backward = copy.deepcopy(base_raw)
        bad_backward["navigation_gestures"]["point_down"]["simulation_only"] = False
        with self.assertRaises(ValueError):
            GestureVocabularySpec(bad_backward)

        bad_unknown = copy.deepcopy(base_raw)
        bad_unknown["runtime_non_trainable_states"]["unknown"]["trainable"] = True
        with self.assertRaises(ValueError):
            GestureVocabularySpec(bad_unknown)

        bad_comm = copy.deepcopy(base_raw)
        bad_comm["communication_mode"]["wheelchair_command_during_communication"] = "FORWARD"
        with self.assertRaises(ValueError):
            GestureVocabularySpec(bad_comm)


if __name__ == "__main__":
    unittest.main()
