# ARGUS Reach Demonstration Guide

## 1. Automated Guided 5-Scenario Demo (No Camera Required)
```bash
.venv/bin/python scripts/run_p20_platform.py demo
```
Walks through:
- **Scenario A:** Patient `Water` -> Caregiver ack & `"Someone is coming"` reply -> Assist display & Companion speech.
- **Scenario B:** Simulator starts `DISARMED` -> explicit arming -> directional motion -> open-palm `STOP` -> tracking-loss `STOP` -> emergency `STOP`.
- **Scenario C:** `SIMULATED POSSIBLE_FALL` -> mobility lock -> Care ack keeps lock -> Care resolve leaves `DISARMED`.
- **Scenario D:** Camera & MQTT disconnect -> safe `STOP` -> reconnect rejects stale messages.
- **Scenario E:** Companion announces request -> reply -> reminder -> privacy mode.

## 2. Live Interactive Demonstration (`launch_intel_demo.sh` & `launch_argus.sh`)
- For the preserved Intel rehearsal flow, use `bash scripts/launch_intel_demo.sh` (`docs/INTEL_LIVE_DEMO_GUIDE.md`).
- For full ARGUS Reach modules, use `bash scripts/launch_argus.sh`.
- Always state clearly on screen and verbally when any Watch/Demo input is `SIMULATED` and that physical motor output is `STOP`.
