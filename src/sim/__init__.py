"""2D virtual differential-drive wheelchair simulation package (software-only)."""

from .simulator import (
    DifferentialDriveSimulator,
    ObstacleRect,
    SimulatorConfig,
    SimulatorState,
    default_arena_obstacles,
    obstacles_for_preset,
    step_hand_only_simulator,
)

__all__ = [
    "DifferentialDriveSimulator",
    "ObstacleRect",
    "SimulatorConfig",
    "SimulatorState",
    "default_arena_obstacles",
    "obstacles_for_preset",
    "step_hand_only_simulator",
]
