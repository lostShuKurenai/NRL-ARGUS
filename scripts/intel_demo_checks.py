"""Camera-free Intel demo diagnostics and synthetic Reach safety walkthrough."""

import argparse
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gaze.calibration_registry import CalibrationRegistry
from src.gaze.model_registry import GazeModelRegistry, compute_file_sha256
from src.hand.model import apply_checkpoint_standardization, load_hand_checkpoint
from src.iot.patient_ui import PatientCommunicationController
from src.iot.protocol import LocalIoTStateStore
from src.runtime.app_state import AppMode, CentralApplicationController


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_models():
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch

    registry = GazeModelRegistry().audit_all()
    gaze_id = "gazenet_ds_cnn_onnx"
    require(registry["models"][gaze_id]["valid"], "DS-CNN registry verification failed.")
    gaze_path = ROOT / "models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx"
    hand_path = ROOT / "models/hand_v2/hand_mlp_v2_selected.pt"
    gaze_digest = compute_file_sha256(gaze_path)
    hand_digest = compute_file_sha256(hand_path)
    require(hand_digest == "0a899e32140b61bc49bedfebe96a96e8a05cfa7f9de3135575bec53d2e74144b",
            "Hand V2 checkpoint hash does not match the preserved release.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(gaze_path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {entry.name: entry.shape for entry in session.get_inputs()}
    require(set(inputs) == {"left_eye", "right_eye", "geometry"}, "Unexpected DS-CNN input names.")
    outputs = session.run(["gaze"], {
        name: np.zeros([size if isinstance(size, int) else 1 for size in shape], dtype=np.float32)
        for name, shape in inputs.items()
    })
    require(outputs[0].shape == (1, 2) and np.isfinite(outputs[0]).all(), "Invalid DS-CNN output.")

    torch.set_num_threads(2)
    hand_model, metadata = load_hand_checkpoint(hand_path)
    features = apply_checkpoint_standardization(np.zeros((1, 104), dtype=np.float32), metadata)
    with torch.inference_mode():
        logits = hand_model(torch.from_numpy(features))
    require(logits.shape == (1, 7) and torch.isfinite(logits).all().item(), "Invalid Hand V2 output.")

    calibrations = CalibrationRegistry(ROOT / "models/gaze/registry")
    profile = calibrations.load_profile(gaze_backend=gaze_id, checkpoint_sha256=gaze_digest,
                                       screen_geometry="1200x900")
    require(profile is not None, "Saved DS-CNN 1200x900 calibration failed integrity checks.")
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "opencv": cv2.__version__, "onnxruntime": ort.__version__, "torch": torch.__version__,
        "gaze_registry_ready": f'{registry["ready_count"]}/{registry["total_models"]}',
        "gaze_sha256": gaze_digest, "gaze_inputs": inputs, "gaze_output": list(outputs[0].shape),
        "hand_sha256": hand_digest, "hand_output": list(logits.shape),
        "hand_feature_schema": metadata["feature_schema_version"],
        "saved_calibration": "DS-CNN p001 1200x900 loaded with matching checkpoint hash",
        "local_camera_nodes": [path.name for path in sorted(Path("/dev").glob("video*"))],
        "scope": "Synthetic tensor inference. Live accuracy and target board timing require separate measurement.",
    }


def walkthrough_reach():
    store = LocalIoTStateStore()
    controller = CentralApplicationController(patient_ui=PatientCommunicationController(iot_store=store))
    try:
        controller.switch_mode(AppMode.MOBILITY_SIM)
        accepted, reason, event = store.inject_simulated_safety_event("POSSIBLE_FALL")
        require(accepted and event["simulated"], f"SIMULATED safety cue failed: {reason}")
        require(not controller.arm_mobility(), "Simulated alert failed to block arming.")
        status, _ = store.acknowledge_safety_event(event["event_id"])
        require(status == "acknowledged" and not controller.arm_mobility(), "Acknowledgement released alert lock.")
        controller.trigger_emergency_stop("synthetic_walkthrough")
        status, _ = store.resolve_safety_event(event["event_id"])
        require(status == "resolved" and not store.supervisor.mobility_locked, "Alert resolution failed.")
        require(not controller.arm_mobility(), "Alert resolution cleared independent E-STOP.")
        controller.reset_emergency_stop()
        require(controller.state_machine.state.value == "DISARMED", "E-STOP reset failed to leave simulation disarmed.")
        require(controller.driver.history and all(
            packet.command.value == "STOP" for packet in controller.driver.history
        ), "Physical STOP invariant failed.")
        return {
            "cue": "SIMULATED POSSIBLE_FALL",
            "alert_active": "arming blocked",
            "acknowledged": "arming still blocked",
            "resolved": "independent E-STOP still latched",
            "explicit_local_reset": "DISARMED",
            "physical_motor": "STOP",
        }
    finally:
        controller.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("models", "reach"))
    args = parser.parse_args()
    try:
        result = check_models() if args.check == "models" else walkthrough_reach()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
