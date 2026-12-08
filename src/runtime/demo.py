"""Competition demonstration workflow using clearly labelled simulated inputs."""

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.camera.base import CameraFrame, CameraStatus
from src.control.commands import WheelchairCommand
from src.hand.base import HandGestureLabel, HandPrediction
from src.iot.protocol import LocalIoTStateStore
from src.runtime.app_state import AppMode, CentralApplicationController

DEMO_LABEL = "COMPETITION DEMO (SIMULATED INPUTS - NOT GENUINE AI ACCURACY)"


@dataclass(frozen=True)
class DemoStageResult:
    """Recorded verification snapshot for one stage of the demonstration."""

    stage: str
    passed: bool
    app_mode: str
    safety_state: str
    simulated_command: str
    physical_motor_command: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sim_frame(ts: float, fid: int) -> CameraFrame:
    return CameraFrame(
        data=np.zeros((480, 640, 3), dtype=np.uint8),
        width=640,
        height=480,
        timestamp_s=ts,
        frame_id=fid,
        status=CameraStatus.OK,
    )


def run_competition_demo_sequence(
    ctrl: CentralApplicationController,
    store: Optional[LocalIoTStateStore] = None,
) -> Dict[str, Any]:
    """Execute & verify all 8 competition demo scenarios with physical motors strictly STOP."""
    stages: List[DemoStageResult] = []
    t = 100.0
    fid = 1
    iot = store or ctrl.patient_ui.iot_store
    if iot is None and ctrl.patient_ui.dashboard_url is None:
        iot = LocalIoTStateStore(heartbeat_timeout_s=5.0, duplicate_window_s=10.0)
        ctrl.patient_ui.iot_store = iot
    if iot is not None:
        iot.record_heartbeat({"device_id": "demo_runner", "seq": 1, "actual_motor_command": "STOP"}, now_s=t)

    # 1. Patient selects simulated Water request via dwell + confirmation (supports legacy & focus4 layouts)
    water_btn = next((b for b in ctrl.patient_ui.buttons if b.label == "Water"), ctrl.patient_ui.buttons[0])
    water_xy = (0.5 * (water_btn.x1 + water_btn.x2), 0.5 * (water_btn.y1 + water_btn.y2))
    ctrl.switch_mode(AppMode.COMMUNICATION, now_s=t)
    t += 0.1
    ctrl.step(frame=_sim_frame(t, fid), cursor_xy=water_xy, tracking_state="ACTIVE", dt_s=0.1, now_s=t)
    t += 1.6
    ctrl.step(frame=_sim_frame(t, fid + 1), cursor_xy=water_xy, tracking_state="ACTIVE", dt_s=1.6, now_s=t)
    confirm_btn = next(
        (b for b in ctrl.patient_ui.buttons if b.request_type == "__CONFIRM_PENDING__" or b.label == "Water"),
        ctrl.patient_ui.buttons[0],
    )
    confirm_xy = (0.5 * (confirm_btn.x1 + confirm_btn.x2), 0.5 * (confirm_btn.y1 + confirm_btn.y2))
    t += 0.1
    ctrl.step(frame=_sim_frame(t, fid + 2), cursor_xy=confirm_xy, tracking_state="ACTIVE", dt_s=0.1, now_s=t)
    t += 1.6
    ctrl.step(frame=_sim_frame(t, fid + 3), cursor_xy=confirm_xy, tracking_state="ACTIVE", dt_s=1.6, now_s=t)
    req_id = ctrl.patient_ui.active_request_id
    stages.append(DemoStageResult(
        stage="1_patient_selects_water",
        passed=bool(req_id is not None and ctrl.patient_ui.active_request_type == "Water"),
        app_mode=ctrl.app_mode.value,
        safety_state=ctrl.state_machine.state.value,
        simulated_command=ctrl.last_sim_state.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"request_id={req_id}, status={ctrl.patient_ui.active_request_status}",
    ))

    # 2 & 3. Caregiver receives & acknowledges; patient receives acknowledgement
    ack_ok = False
    if iot is not None and req_id is not None:
        rec = iot.acknowledge_request(req_id, acknowledged_by="demo_caregiver")
        ack_ok = rec is not None
        ctrl.patient_ui.poll_caregiver_feedback(now_s=t + 1.0, min_interval_s=0.0)
    stages.append(DemoStageResult(
        stage="2_caregiver_ack_and_patient_feedback",
        passed=bool(ack_ok and ctrl.patient_ui.active_request_status == "ACKNOWLEDGED"),
        app_mode=ctrl.app_mode.value,
        safety_state=ctrl.state_machine.state.value,
        simulated_command=ctrl.last_sim_state.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=ctrl.patient_ui.caregiver_feedback,
    ))

    # 4. Switch to MOBILITY_SIM (starts DISARMED STOP) then explicitly arm simulation
    ctrl.switch_mode(AppMode.MOBILITY_SIM, now_s=t + 1.1)
    starts_disarmed = (not ctrl.last_sim_state.simulated_armed) and (ctrl.last_sim_state.active_command == WheelchairCommand.STOP)
    armed = ctrl.arm_mobility(now_s=t + 1.2)
    stages.append(DemoStageResult(
        stage="3_switch_to_mobility_sim_explicit_arm",
        passed=bool(starts_disarmed and armed),
        app_mode=ctrl.app_mode.value,
        safety_state=ctrl.state_machine.state.value,
        simulated_command=ctrl.last_sim_state.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"starts_disarmed={starts_disarmed}, explicit_armed={armed}",
    ))

    # 5. Hand commands control the virtual wheelchair (POINT_UP -> FORWARD)
    t_m = t + 1.5
    ctrl.step(
        frame=_sim_frame(t_m, 10),
        hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.94, t_m),
        hand_model_available=True,
        dt_s=0.1,
        now_s=t_m,
    )
    t_m += 0.30
    dec_fwd, sim_fwd = ctrl.step(
        frame=_sim_frame(t_m, 11),
        hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.94, t_m),
        hand_model_available=True,
        dt_s=0.15,
        now_s=t_m,
    )
    stages.append(DemoStageResult(
        stage="4_hand_controls_virtual_wheelchair",
        passed=(sim_fwd.active_command == WheelchairCommand.FORWARD and sim_fwd.x_m > 1.2),
        app_mode=ctrl.app_mode.value,
        safety_state=dec_fwd.state.value,
        simulated_command=sim_fwd.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"pose=({sim_fwd.x_m:.2f}, {sim_fwd.y_m:.2f})",
    ))

    # 6. Obstacle guard prevents a simulated collision (approach 'table' obstacle [2.2, 1.5]..[3.3, 2.7])
    ctrl.simulator.x_m = 1.65
    ctrl.simulator.y_m = 2.0
    ctrl.simulator.theta_rad = 0.0
    collision_halted = False
    for step_i in range(6):
        t_m += 0.12
        _, sim_obs = ctrl.step(
            frame=_sim_frame(t_m, 20 + step_i),
            hand_prediction=HandPrediction(HandGestureLabel.POINT_UP, 0.94, t_m),
            hand_model_available=True,
            dt_s=0.12,
            now_s=t_m,
        )
        if sim_obs.collision_prevented and sim_obs.active_command == WheelchairCommand.STOP:
            collision_halted = True
            break
    stages.append(DemoStageResult(
        stage="5_obstacle_guard_prevents_collision",
        passed=collision_halted,
        app_mode=ctrl.app_mode.value,
        safety_state=ctrl.state_machine.state.value,
        simulated_command=ctrl.last_sim_state.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"collision_reason={ctrl.last_sim_state.collision_reason}",
    ))

    # 7. Emergency STOP halts simulated movement immediately
    t_m += 0.12
    dec_estop, sim_estop = ctrl.step(
        frame=_sim_frame(t_m, 30),
        hand_prediction=HandPrediction(HandGestureLabel.CLOSED_FIST, 0.95, t_m),
        hand_model_available=True,
        dt_s=0.05,
        now_s=t_m,
    )
    stages.append(DemoStageResult(
        stage="6_closed_fist_emergency_stop",
        passed=(sim_estop.emergency_stop and sim_estop.active_command == WheelchairCommand.STOP),
        app_mode=ctrl.app_mode.value,
        safety_state=dec_estop.state.value,
        simulated_command=sim_estop.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"reason={dec_estop.reason}",
    ))

    # 8. Camera/tracking loss forces safe STOP & cancels pending dwell
    ctrl.reset_emergency_stop(now_s=t_m + 0.1)
    ctrl.switch_mode(AppMode.COMMUNICATION, now_s=t_m + 0.2)
    ctrl.step(frame=_sim_frame(t_m + 0.3, 35), cursor_xy=water_xy, tracking_state="ACTIVE", dt_s=0.6, now_s=t_m + 0.3)
    dec_lost, sim_lost = ctrl.step(frame=None, cursor_xy=None, tracking_state="TRACKING_LOST", dt_s=0.1, now_s=t_m + 0.4)
    stages.append(DemoStageResult(
        stage="7_camera_loss_safe_stop_and_dwell_cancel",
        passed=(ctrl.patient_ui.dwell_elapsed_s == 0.0 and sim_lost.active_command == WheelchairCommand.STOP),
        app_mode=ctrl.app_mode.value,
        safety_state=dec_lost.state.value,
        simulated_command=sim_lost.active_command.value,
        physical_motor_command=ctrl.driver.current_command.value,
        detail=f"dwell_elapsed={ctrl.patient_ui.dwell_elapsed_s}, state={dec_lost.state.value}",
    ))

    all_passed = all(s.passed and s.physical_motor_command == "STOP" for s in stages)
    return {
        "demo_label": DEMO_LABEL,
        "all_stages_passed": all_passed,
        "physical_motor_command_enforced": "STOP",
        "stages": [s.to_dict() for s in stages],
    }
