# P16 Assistive Gesture Vocabulary & Dataset Plan (`docs/P16_GESTURE_DATASET_PLAN.md`)

## 1. Non-Destructive Preservation of Hand V2

- Current production default remains **Hand V2** (`configs/gesture_vocabulary.json`, 7 classes: `OPEN_PALM`, `CLOSED_FIST`, `POINT_UP`, `POINT_LEFT`, `POINT_RIGHT`, `POINT_DOWN`, `OTHER_HAND`, feature schema `v2_isotropic_geom_86d`).
- **No existing Hand V2 data was relabeled** and no training weights were altered in P15.

---

## 2. Proposed P16 Additional Patient/Safety Vocabulary

Defined cleanly in `configs/gesture_vocabulary_p16_proposal.json`:

1. `YES`: Quick patient affirmation (`thumbs_up_clear_vertical`), `mobility_allowed=false`, min hold `5` frames.
2. `NO`: Quick patient denial/cancel (`thumbs_down_or_flat_swipe_hold`), `mobility_allowed=false`, min hold `5` frames.
3. `HELP`: Dedicated assistive alert (`two_finger_peace_or_sos_hold_distinct_from_open_palm`), escalates to `HELP_REQUEST` in `SafetyEventSupervisor`.
4. `REST`: Non-gaze / manual Rest Eyes toggle trigger (`three_finger_salute_hold`), `mobility_allowed=false`.
5. `EMERGENCY`: Sustained urgent hold (`>=1.2s`) separated cleanly from navigation `CLOSED_FIST` E-STOP or latched alongside E-STOP + `HELP_REQUEST`.

---

## 3. Collection & Evaluation Protocol (P16 Pre-Training Checklist)

- **Separate Dataset Directory**: `data/hand_p16/` (never overwriting `data/hand/` or V2 checkpoints).
- **Participant-Disjoint Splits**: Minimum `>=10` participants across varied lighting (indoor bulb, window backlight, low light) and camera angles (`640x480` RGB unmirrored), keeping strict participant-level train/val/test separation.
- **Hard Negative Mining**: Deliberately record natural transition frames between `OPEN_PALM`, `POINT_UP`, and `HELP` plus resting hands as `OTHER_HAND`.
- **Release Gate**: Must maintain 100% E-STOP (`CLOSED_FIST`) and `OPEN_PALM` recall >= V2 baseline with <= 1% false movement triggers before replacing V2.
