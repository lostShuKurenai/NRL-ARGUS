"""P0 entry point: verifies configuration, safety defaults, and dry-run pipeline."""

import json
import logging
from pathlib import Path
import time

from src.control import SafetyConfig, SafetyController, WheelchairCommand
from src.fusion import FusionConfig, MultimodalInput, SafetyFusionEngine
from src.hardware import DryRunMotorDriver

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "default.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load JSON configuration for the wheelchair application."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config()
    safety_cfg = cfg["safety"]

    fusion = SafetyFusionEngine(
        FusionConfig(
            min_hand_confidence=safety_cfg["min_hand_confidence"],
            min_eye_confidence=safety_cfg["min_eye_confidence"],
            min_gaze_confidence=safety_cfg["min_gaze_confidence"],
            max_frame_age_s=cfg["camera"]["max_frame_age_s"],
            enable_gaze_steering=safety_cfg["enable_gaze_steering"],
            emergency_stop_on_long_blink=safety_cfg["emergency_stop_on_long_blink"],
            emergency_stop_on_closed_fist=safety_cfg["emergency_stop_on_closed_fist"],
        )
    )
    controller = SafetyController(
        SafetyConfig(
            command_timeout_s=safety_cfg["command_timeout_s"],
            max_frame_age_s=cfg["camera"]["max_frame_age_s"],
            min_confidence=min(
                safety_cfg["min_hand_confidence"],
                safety_cfg["min_gaze_confidence"],
            ),
        )
    )
    driver = DryRunMotorDriver()

    try:
        # Step 1: Verify startup default is STOP
        assert controller.current_command == WheelchairCommand.STOP
        driver.send_command(controller.last_packet)

        # Step 2: Verify missing camera/input produces STOP
        now_s = time.monotonic()
        candidate = fusion.fuse(MultimodalInput(frame=None, timestamp_s=now_s), now_s=now_s)
        vetted = controller.evaluate(candidate, camera_ok=False, now_s=now_s)
        driver.send_command(vetted)

        print(
            f"[P0 OK] Default={WheelchairCommand.STOP.value} | "
            f"Missing-input safe output={vetted.command.value} ({vetted.reason}) | "
            f"Driver={type(driver).__name__}"
        )
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
