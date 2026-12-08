# ARGUS Watch — Clinical & Safety Limitations

**IMPORTANT: ARGUS Watch is NOT a medical diagnostic device and is NOT clinically approved.**

1. **No Medical Diagnosis:** ARGUS Watch never diagnoses epilepsy, seizures, stroke, syncope, or unconsciousness. Output labels strictly use uncertain phrasing (`POSSIBLE_FALL`, `POSSIBLE_SEIZURE`, `NO_RESPONSE`, `Tracking unavailable`, `Camera obstructed`).
2. **Stillness is Not Unconsciousness:** Remaining motionless or sleeping does NOT generate an unconsciousness alert (`patient_inactivity_only=True` suppresses alerts). `NO_RESPONSE` is generated only after an explicit caregiver-initiated check-in expires while camera tracking is healthy.
3. **Unvalidated Clinical Instructions:** Any proposed seizure first-aid text or emergency escalation steps must be treated as unreviewed placeholders (`clinician_care_plan_placeholder`) until approved by a qualified clinician.
4. **No External Emergency Calls:** The 30-second escalation timer logs simulated local escalation only and does not dial emergency services or send real SMS/calls.
5. **Safe Testing Policy:** Never ask a patient or volunteer to deliberately fall or imitate a dangerous seizure; validate using consented recorded clips or safe synthetic inputs.
