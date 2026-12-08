# P19 MQTT Validation Report (ARGUS Link)

**Timestamp:** `2026-12-08T16:55+05:30`
**Module:** `src/reach/mqtt_transport.py`

---

## 1. Security, Freshness & Reliability Controls Verified

| Control | Implementation | Verification |
| --- | --- | --- |
| **Nested Forbidden Key Guard** | `find_forbidden_keys_recursive()` scans nested dicts/lists on both publish & subscribe | `tests.test_p19_link_and_edge`: rejects nested `motor_pwm` and `raw_landmarks` |
| **Topic Prefix ACL Guard** | Validates `topic.startswith(f"argus/{patient_id}/")` | Unauthorized patient prefix rejected (`unauthorized_topic_prefix`) |
| **Inbound Mobility Prohibition** | `argus/<pid>/chair` rejects any inbound publish unconditionally | `inbound_mobility_topic_forbidden` logged |
| **Retained & Expired/Stale Rejection** | Rejects `retained=True`, `abs(now - timestamp_s) > max_message_age_s`, and `now > expires_at_s` | `retained_message_rejected`, `expired_message_rejected` verified |
| **Deduplication & Bounded Offline Queue** | `deque(maxlen=512)` seen IDs + `deque(maxlen=64)` offline buffer flushed on reconnect | Offline queue buffers & flushes on `start()`; duplicate `event_id` rejected |
| **Zero Embedded Secrets** | `ARGUS_MQTT_USER` / `ARGUS_MQTT_PASSWORD` read exclusively from env + mTLS config fields | Verified in `MQTTBrokerConfig.to_sanitized_dict()` |

*Note: Local Mosquitto broker and `paho-mqtt` are not installed in this workstation environment; all live broker tests used `MockMQTTTransport`. Optional `PahoMQTTTransport` stays lazy and safe when absent.*
