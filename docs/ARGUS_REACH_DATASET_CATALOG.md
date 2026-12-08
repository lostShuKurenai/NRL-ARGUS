# ARGUS Reach Dataset Catalog

| Dataset | Location / Reference | Samples & Scope | Licensing / Privacy Notes |
| --- | --- | --- | --- |
| **Hand V2 `p001` Landmarks** | `data/raw/hand_landmarks/p001/` & `data/processed/` | `4,200` valid samples across `6` sessions (`s01..s06`), `7` classes (`600`/class), `Right=2,116` / `Left=2,084`, `0` duplicates | Numerical `21x3` landmarks only; single participant (`p001`) — NOT cross-participant |
| **MPIIFaceGaze (External / Colab)** | Colab Drive workflow (`mpii_prepared.npz`) | `~37,667` images (`37,660` accepted), `15` participants (`p00/p01/p10` test split) | Academic research license; processed in Colab, not stored locally |
| **Personalized Gaze Calibration** | `models/gaze/registry/p001/` | `1200x900` DS-CNN ONNX calibrated profile (`0.1170` RMSE) | Per-user/per-camera/per-hash isolated JSON |
| **P16 Multi-User Hand Dataset (Pending)** | `data/hand_p16/` (collector ready) | Target `>= 10` participants across lighting, distances, and `p16_reach_exp` | Numerical landmarks + anonymized IDs only (`docs/P16_MULTI_USER_DATA_COLLECTION_GUIDE.md`) |
| **UR Fall / UP-Fall / Le2i (Audited, Not Downloaded)** | External academic sources (`reports/P17_DATASET_AND_LICENSE_AUDIT.md`) | Walking/standing room falls | Not downloaded; domain gap vs wheelchair users; synthetic replay used locally |
