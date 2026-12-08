# ARGUS Companion — Virtual Robot User Guide

## Launching Virtual Companion
```bash
# Interactive window synced with local ARGUS Care dashboard
.venv/bin/python scripts/run_companion.py --dashboard-url http://127.0.0.1:8765 --tts

# Scripted headless demonstration
.venv/bin/python scripts/run_companion.py --demo --headless --max-frames 3
```

## Controls
- `[P]`: Toggle Privacy Mode (pauses announcements & switches face to Privacy/Sleep).
- `[R]`: Deliver next queued caregiver reminder (e.g., Water check-in).
- `[Q]` / `[Esc]`: Exit cleanly.

## Safety & Scope
- Virtual Companion never controls wheelchair mobility (`can_control_mobility = False`).
- Medicine reminders are schedule prompts only and never suggest dosages or change prescriptions.
- Physical ESP32 hardware actuation remains disabled (`HARDWARE_DISABLED`).
