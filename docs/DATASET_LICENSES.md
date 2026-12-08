# Dataset Licenses & Provenance — NRL_ARGUS

> **Publication Rule:** No external benchmark dataset images or private participant recordings are committed to the public GitHub repository (`data/` is excluded by `.gitignore`).

| Dataset | Scope in NRL_ARGUS | License & Terms | Redistribution Decision |
| :--- | :--- | :--- | :--- |
| **MPIIFaceGaze** (Max Planck Institute for Informatics) | External gaze pretraining/validation (`37,660` accepted samples across 15 participants, split disjointly by participant in Colab) | **CC BY-NC-SA 4.0** (Non-Commercial Scientific Purposes Only, Attribution, ShareAlike) | **Excluded from public repo.** Users wishing to retrain must obtain the dataset independently under MPI-INF terms. |
| **ETH-XGaze / Gaze360 / GazeCapture** | Audited in `docs/GAZE_DATASET_AND_MODEL_REPORT.md` only | CC BY-NC-SA 4.0 / Custom Non-Commercial / Custom MIT Academic | **Not downloaded; not redistributed.** |
| **UR Fall / UP-Fall / Le2i** | Audited in `reports/P17_DATASET_AND_LICENSE_AUDIT.md` only | Academic research licenses; clinical consent constraints | **Not downloaded; not redistributed.** Watch evaluation uses synthetic replay or user-supplied local clips. |
| **Hand V2 `p001` Landmarks** (`data/raw/hand_landmarks/p001/`, `data/processed/`) | `4,200` numerical `21x3` landmarks across 6 single-participant sessions (`s01..s06`) | Private local research data created by project author | **Excluded from public repo** via `.gitignore` pending explicit participant release approval. |
| **Local Diagnostic Snapshots & Personal Gaze Calibration** (`data/raw/*.png`, `models/gaze/registry/p001/`) | Development debugging PNGs & `p001` personalized camera screen calibrations | Private local host imagery / user data | **Strictly excluded from public repo.** |
