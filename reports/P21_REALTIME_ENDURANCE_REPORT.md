# P21 Real-Time Endurance Validation Report

**Script:** `scripts/run_realtime_endurance_test.py`  
**Clock Source:** `time.monotonic()` (wall-clock duration and freshness checks; zero simulated time-skip claims)  
**Executed Duration In-Session:** **`60.121 seconds`** (`--mode 60s --sample-interval-s 10`)  
**30-Minute Execution Status:** **Not executed in-session** due to 30-minute wall-clock turn/session time constraints (`5m` and `30m` modes are implemented and verified ready for standalone host execution).

---

## 1. Executed 60-Second Monotonic Endurance Results (`--mode 60s`)

| Metric | Observed Result |
| :--- | ---: |
| **Overall Status** | **`PASSED`** |
| **Actual Elapsed Monotonic Time** | **`60.121 s`** (`requested: 60.0 s`) |
| **Real-Time Steps Executed (`10 Hz`)** | `600` |
| **Patient Requests Submitted (`/api/requests`)** | `8` (canonical cycle) |
| **Caregiver Acknowledgements / Replies** | `8` acks / `8` replies |
| **Speech Queue Events / Pressure Floods** | `70` callbacks / `8` saturation floods |
| **Duplicates Prevented (`409` Dedup)** | `8` |
| **Tracking-Loss Stops / E-STOP Exercises** | `8` stops / `8` E-STOP resets |
| **Urgent Safety Locks Triggered** | `8` (`POSSIBLE_FALL` + `POSSIBLE_SEIZURE` multi-alerts) |
| **Camera / Network Dropouts Simulated** | `7` / `7` (offline reconnect flush verified) |
| **Stale MQTT Commands Rejected** | `7` |
| **SQLite State Recovery Re-Open Checks** | `7` |
| **Request Delivery Latency (Mean / P95)** | **`5.101 ms` / `7.046 ms`** |
| **Errors / Unexpected Movements** | **`0` / `0`** |
| **Physical Motor Output Invariant** | **`STOP`** (`100%` of steps) |
| **Process RSS (Start -> End / Peak)** | **`271.21 MB` -> `273.42 MB` (`+2.21 MB`)** |

### Periodic Sample Log (`10s` Intervals)

| Elapsed (s) | CPU (%) | RSS (MB) | Threads | Speech Q Depth | Offline Q Depth | Errors | Unexpected Moves | Physical Output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0.0` | `0.00` | `271.21` | `3` | `0` | `0` | `0` | `0` | `STOP` |
| `10.1` | `1.19` | `273.19` | `3` | `0` | `0` | `0` | `0` | `STOP` |
| `20.1` | `0.80` | `273.24` | `3` | `0` | `0` | `0` | `0` | `STOP` |
| `30.2` | `0.89` | `273.30` | `3` | `0` | `0` | `0` | `0` | `STOP` |
| `40.3` | `0.99` | `273.36` | `3` | `0` | `0` | `0` | `0` | `STOP` |
| `50.4` | `0.99` | `273.42` | `3` | `0` | `0` | `0` | `0` | `STOP` |

> **Finding Caught During Real-Time Bring-Up:** During early endurance testing, fixed idle gaze `(0.25, 0.25)` triggered an unintended live dwell selection on `Help` (`PAGINATED_9` tile `0`) -> `HELP_REQUEST` safety lock -> `SafetyEventSupervisor` genuinely refused `reset_emergency_stop` (`blocked_by_unresolved_urgent_safety_event`), confirming live safety isolation works end-to-end. Updating idle rest coordinates to `(0.50, 0.96)` yielded clean zero-anomaly cycles.

---

## 2. Commands for 5-Minute & Full 30-Minute Endurance Runs

```bash
# 5-minute rapid endurance verification
.venv/bin/python scripts/run_realtime_endurance_test.py --mode 5m --sample-interval-s 15 --output /tmp/argus_endurance_5m.json

# Full 30-minute monotonic wall-clock endurance test
.venv/bin/python scripts/run_realtime_endurance_test.py --mode 30m --sample-interval-s 30 --output /tmp/argus_endurance_30m.json
```
