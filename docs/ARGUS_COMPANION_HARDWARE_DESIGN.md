# ARGUS Companion Hardware Design Plan

**Status:** Design & software contract only (`ESP32CompanionContract(physical_hardware_enabled=False)`). No motors, servos, or firmware flashing executed in this session.

---

## 1. Proposed Bedside / Armrest Companion Node Architecture

| Component | Target Spec | Role & Offloading |
| --- | --- | --- |
| **Compute Node** | **Raspberry Pi 4B (4 GB)** or Local Hub | Runs gaze, hand, Watch pose/motion AI, Care HTTP server, and MQTT broker |
| **Microcontroller** | **ESP32-S3** (dual-core Wi-Fi) | Lightweight MQTT display/audio client only (never runs gaze or pose inference) |
| **Display** | 2.4" SPI TFT or 1.3" I2C OLED (`SSD1306`/`ILI9341`) | Renders synchronized Companion expression state (`IDLE`, `SPEAKING`, `ALERT`, `PRIVACY_MODE`) |
| **Audio** | I2S DAC (`MAX98357A`) + 3W 4Ω speaker | Plays chimes & short local spoken clips |
| **Optional Camera** | USB/UVC webcam on Pi Hub (or secondary ESP32-CAM snapshot stream if authorized) | Feeds `MultiCameraWatchFusion` secondary viewpoint; **single-camera urgent events never suppressed** |
| **Optional Pan Mech** | Micro-servo (disabled by default: `supports_pan_tilt_servo=False`, `max_servo_speed_dps=0.0`) | Strictly non-drivetrain; isolated from wheelchair motors |
| **Power & Privacy** | Isolated 5V USB-C PD supply + physical hardware microphone/camera mute toggle + LED privacy indicator | Zero raw frames or landmarks sent over `argus/p1/companion` |
