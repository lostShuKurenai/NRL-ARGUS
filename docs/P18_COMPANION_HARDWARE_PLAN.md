# P18 ARGUS Companion Hardware Plan (`docs/P18_COMPANION_HARDWARE_PLAN.md`)

## 1. P15 Software & Virtual Interface (`src/reach/companion.py`)

ARGUS Companion runs virtually inside P15 with:
- Visual expression state machine (`IDLE`, `LISTENING`, `SPEAKING`, `ALERT`, `RESTING`) via `VirtualCompanionController`.
- Gentle patient confirmation & caregiver reminder queue (`Water`, `Medicine`, `Check-in`) integrated cleanly with `SpeechQueueService`.
- OpenCV badge renderer (`render_companion_badge`) displaying calm visual status cues.

---

## 2. Future ESP32 Hardware Node Contract (`ESP32CompanionContract`)

Hardware output remains **strictly disabled** in P15 (`physical_hardware_enabled = False`, returning `HARDWARE_DISABLED` on direct calls):
- **MCU**: ESP32 / ESP32-S3 communicating over MQTT topic `argus/p1/companion` using `argus_reach_v1` JSON envelopes.
- **Display**: 1.3" or 2.4" OLED/TFT rendering synchronized eye expressions (`IDLE`/`SPEAKING`/`ALERT`/`RESTING`) — zero patient PII or raw camera data.
- **Audio DAC**: I2S amplifier (`MAX98357A`) for short chimes or synthesized cues paired with bedside speaker.
- **Mechanical Pan/Tilt**: Optional quiet micro-servos disabled by default (`supports_pan_tilt_servo=False`, `max_servo_speed_dps=0.0`); never linked to wheelchair drivetrain.
- **Enclosure & Safety**: Low-voltage isolated USB-C 5V bedside/armrest mount, physical hardware mute switch, no exposed sharp edges or pinch points.
