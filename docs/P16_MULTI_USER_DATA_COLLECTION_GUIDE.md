# P16 Multi-User Hand Data Collection Guide

## Purpose
Hand V2 (`models/hand_v2/hand_mlp_v2_selected.pt`) achieved `91.00%` accuracy on held-out session `s06` of a single participant (`p001`). Cross-participant generalization requires collecting consented sessions across `>= 10` diverse participants without storing raw identifiable webcam frames.

## Launch Commands
```bash
# Audit existing sessions (read-only)
.venv/bin/python scripts/collect_hand_dataset.py --audit-only

# Collect Hand V2 7-class session for participant p002
.venv/bin/python scripts/collect_hand_dataset.py --participant-id p002 --session-id 20261209_s01 --vocabulary-version v2_7class --lighting indoor_warm --distance mixed_near_med_far

# Collect experimental P16 Reach vocabulary session (separate directory recommended)
.venv/bin/python scripts/collect_hand_dataset.py --participant-id p002 --session-id 20261209_reach_s01 --raw-dir data/hand_p16 --vocabulary-version p16_reach_exp
```

## Collection Protocol Diversity Checklist
- Vary hand sizes, skin tones, and Left vs Right hands (`--target-per-hand 50` collects 50 Right + 50 Left per class).
- Vary camera distances (`0.4 m`, `0.7 m`, `1.1 m`), indoor/window lighting, and cluttered backgrounds.
- Record natural resting/transition poses under `other_hand` for hard-negative mining.
- Keep physical motors strictly disabled (`DryRunMotorDriver`, `STOP`) and store only numerical 21×3 landmarks + anonymized IDs.
