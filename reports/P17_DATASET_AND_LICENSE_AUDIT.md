# P17 Dataset and License Audit (ARGUS Watch)

**Timestamp:** `2026-12-08T16:30+05:30`

---

## 1. Candidate Fall & Monitoring Datasets Reviewed (Not Auto-Downloaded)

| Dataset | Source / Scope | Licensing & Access Notes | Wheelchair-User Applicability & Limitations |
| --- | --- | --- | --- |
| **UR Fall Detection Dataset** (Kwolek & Kepski, Rzeszow Univ. of Technology) | `70` sequences (`30` falls + `40` ADLs), RGB + Depth + accelerometer | Academic/research download; verify institutional terms per deployment | Walking/standing room falls only; **does not model seated wheelchair transfers, forward slump, or caregiver-assisted transfers** |
| **UP-Fall Detection Dataset** (Martinez-Villasenor et al., *Sensors* 2019) | Multi-modal (`17` subjects, `11` activities, wearable + cameras) | Academic research dataset (requires consent/license review) | Young healthy actors simulating falls from standing/walking; **domain gap for elderly/mobility-impaired wheelchair users** |
| **Le2i Fall Detection Dataset** (Charfi et al., Univ. of Burgundy) | Single RGB camera room clips (`home`, `coffee room`, `office`, `lecture room`) | Research request/terms; verify redistribution restrictions | Varying viewpoints & occlusions; **lacks wheelchair-specific transfer/reaching negative examples** |
| **Clinical Seizure Video** | Clinical EEG-video monitoring | Restricted clinical/IRB/HIPAA-equivalent consent | **Unavailable locally without clinical ethics approval**; unrelated public action datasets must NOT be mislabelled as seizure classifiers |

## 2. Policy Applied in P17

- **Zero unauthorized multi-GB dataset downloads** on the 8 GB development laptop.
- All local Watch tests use clearly labelled `SIMULATED` / synthetic replay sequences (`ReplayWatchBackend`, `SimulatedWatchSource`) and `RecordedVideoWatchSource`.
- Ground-truth sensitivity/specificity metrics on real wheelchair-user falls and clinical seizure events are **NOT claimed**.
