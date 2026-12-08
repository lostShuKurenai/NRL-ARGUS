"""Multimodal decision fusion, safety state machine, and caregiver communication."""

from .communication import CaregiverCommunicator, CaregiverEvent, CommunicationIntent
from .engine import (
    FusionConfig,
    HAND_COMMAND_MAPPINGS,
    MultimodalFusionBase,
    MultimodalInput,
    SafetyFusionEngine,
)
from .state_machine import (
    FusionDecision,
    ModalityAvailability,
    MultimodalSafetyStateMachine,
    StateMachineConfig,
    SystemState,
)

__all__ = [
    "CaregiverCommunicator",
    "CaregiverEvent",
    "CommunicationIntent",
    "FusionConfig",
    "FusionDecision",
    "HAND_COMMAND_MAPPINGS",
    "ModalityAvailability",
    "MultimodalFusionBase",
    "MultimodalInput",
    "MultimodalSafetyStateMachine",
    "SafetyFusionEngine",
    "StateMachineConfig",
    "SystemState",
]