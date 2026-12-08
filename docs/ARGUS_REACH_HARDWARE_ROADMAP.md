# ARGUS Reach Hardware Roadmap

1. **Phase 1 (Completed in Software):** Dry-run `STOP` driver, `nrl_argus_uart_v1` CRC/TTL/seq/watchdog/sensor contract, disabled `ESP32CompanionContract`, `< 25 MB` Raspberry Pi 4B bundle.
2. **Phase 2 (Raspberry Pi 4B + Camera Validation):** Deploy `scripts/package_pi_deployment.py` bundle onto physical Pi 4B (4 GB ARM64), run `diagnose_pi_runtime.py`, measure real ARM64 FPS/thermals/RAM, and verify local Mosquitto + TLS.
3. **Phase 3 (Companion Bench Node):** Wire ESP32-S3 + SPI TFT/OLED + I2S DAC (`MAX98357A`) + hardware privacy switch powered via isolated 5V USB-C PD (`docs/ARGUS_COMPANION_HARDWARE_DESIGN.md`).
4. **Phase 4 (Wheelchair Bench Integration — Wheels Raised Only):** Confirm motor stall currents, fusing, opto/rail isolation, independent physical NC E-STOP mushroom switch, ultrasonic/ToF obstacle + drop sensors, and diagnostic firmware (`docs/ARGUS_HARDWARE_BENCH_TEST_PLAN.md`).
5. **Phase 5 (Clinical & Ethics Gate):** Clinical review of care plans, IRB/ethics consent for multi-participant gaze/hand/Watch trials, and independent hardware safety certification before any powered floor trial.
