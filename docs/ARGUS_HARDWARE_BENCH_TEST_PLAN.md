# ARGUS Hardware Bench Test Plan

**Warning:** Do NOT connect physical wheelchair motors or conduct rider tests until all prerequisites below are verified.

## 1. Component & Electrical Compatibility Checklist
1. **Compute & MCU:** Raspberry Pi 4B (5V/3A official PSU) <-> ESP32-S3 (`3.3V` logic UART or isolated USB-UART). Verify logic-level compatibility (`3.3V` RX/TX, zero `5V` direct GPIO connection to ESP32).
2. **Power & Fusing:** Battery pack -> main inline fuse sized to continuous/stall rating -> isolated DC-DC buck converters for logic (`5V`) vs motor power rail, common ground star topology, flyback/transient protection.
3. **Motor Driver & Geared Motors:** Confirm rated voltage, continuous current, and **stall current** before selecting driver & fuse values; no unverified pin mappings.
4. **Independent Physical E-STOP:** Hardwired NC mushroom switch cutting motor driver supply/enable independently of Raspberry Pi and ESP32 software.
5. **Sensors:** Front/rear obstacle sensors, front/rear drop sensors, companion OLED/speaker (`I2S MAX98357A`), USB UVC webcam.

## 2. Mandatory Bench Test Sequence (Wheels Raised Off Ground)
1. Verify physical E-STOP interrupts motor rail immediately with zero MCU involvement.
2. Flash diagnostic-only firmware (no drive actuation) and verify UART CRC, `seq`, `ttl_ms <= 250 ms`, and `watchdog_ttl_expired` -> `STOP`.
3. Verify obstacle & drop sensor triggers force `STOP`.
4. Only after bench sign-off with wheels raised, conduct supervised low-speed unloaded motor checks.
