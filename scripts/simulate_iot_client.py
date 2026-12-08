"""Local IoT client simulation exercising heartbeats, duplicate guard, ack, and disconnect detection."""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.iot import CaregiverDashboardServer, LocalIoTStateStore


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


def _get_json(url: str) -> dict:
    with urlopen(url, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_local_iot_simulation(base_url: str | None = None) -> dict:
    """Run an end-to-end local IoT protocol simulation (self-contained if base_url is None)."""
    server = None
    if base_url is None:
        store = LocalIoTStateStore(heartbeat_timeout_s=0.6, duplicate_window_s=5.0)
        server = CaregiverDashboardServer(host="127.0.0.1", port=0, store=store)
        server.start(background=True)
        base_url = server.url

    try:
        hb_code, hb_res = _post_json(
            f"{base_url}/api/heartbeat",
            {
                "device_id": "nrl_argus_pi_sim",
                "seq": 1,
                "hand_gesture": "open_palm",
                "eye_state": "OPEN",
                "gaze_direction": "CENTER",
                "safety_state": "COMMUNICATION",
                "simulated_direction": "STOP",
                "actual_motor_command": "STOP",
                "fps": 29.1,
                "inference_latency_ms": 17.5,
            },
        )
        r1_code, r1 = _post_json(
            f"{base_url}/api/requests",
            {"request_type": "Water", "request_id": "sim_req_001", "source": "iot_sim"},
        )
        dup_code, dup = _post_json(
            f"{base_url}/api/requests",
            {"request_type": "Water", "source": "iot_sim"},
        )
        ack_code, ack = _post_json(
            f"{base_url}/api/requests/sim_req_001/ack",
            {"acknowledged_by": "caregiver_sim"},
        )
        motor_code, motor_res = _post_json(f"{base_url}/api/motor", {"command": "FORWARD"})
        connected_state = _get_json(f"{base_url}/api/state")

        # Wait past heartbeat timeout when using self-contained short timeout
        disconnected_state = None
        if server is not None:
            time.sleep(0.75)
            disconnected_state = _get_json(f"{base_url}/api/state")

        return {
            "base_url": base_url,
            "heartbeat": {"status": hb_code, **hb_res},
            "create_request": {"status": r1_code, "accepted": r1.get("accepted")},
            "duplicate_prevention": {"status": dup_code, "accepted": dup.get("accepted"), "reason": dup.get("reason")},
            "acknowledge": {"status": ack_code, "status_after": (ack.get("request") or {}).get("status")},
            "motor_control_blocked": {"status": motor_code, **motor_res},
            "connected_status": connected_state["connection"]["status"],
            "disconnected_status_after_timeout": (
                disconnected_state["connection"]["status"] if disconnected_state else "not_tested_external_url"
            ),
        }
    finally:
        if server is not None:
            server.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate local IoT telemetry & caregiver events")
    parser.add_argument("--url", default=None, help="Optional running dashboard URL (default: ephemeral localhost)")
    args = parser.parse_args()
    summary = run_local_iot_simulation(base_url=args.url)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
