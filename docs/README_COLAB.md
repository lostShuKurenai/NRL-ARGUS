# NRL_ARGUS — Portable Google Colab Training Guide (`ARGUS-GazeNet`)

> **Safety Notice:** `ARGUS-GazeNet` is strictly for webcam-based screen cursor control and assistive caregiver communication. Hand gestures remain solely responsible for wheelchair mobility, and physical motor outputs remain disabled (`STOP`).

---

## 1. Authorized MPIIFaceGaze Dataset Acquisition

1. Open the official DaRUS repository page or project portal:
   - Official DaRUS DOI: **https://doi.org/10.18419/DARUS-3240**
   - Project page: **https://perceptualui.org/research/datasets/MPIIFaceGaze/**
2. Review and accept the **CC BY-NC-SA 4.0** license (**non-commercial scientific research use only**).
3. Download the official `MPIIFaceGaze.zip` / `Data.zip` archive (~`940 MB`).
4. Upload the archive (or extracted `MPIIFaceGaze/` folder containing `p00/`–`p14/`) to your Google Drive at:
   - `/MyDrive/NRL_ARGUS_COLAB/datasets/MPIIFaceGaze.zip` (or `/MyDrive/NRL_ARGUS_COLAB/datasets/MPIIFaceGaze/`)

*(Do NOT redistribute the dataset or claim commercial compatibility for models trained on CC BY-NC-SA 4.0 data.)*

---

## 2. Google Drive Folder Structure

```text
MyDrive/NRL_ARGUS_COLAB/
├── ARGUS_GazeNet_Colab.zip          # Upload this portable training package here
├── datasets/
│   └── MPIIFaceGaze.zip             # Or extracted MPIIFaceGaze/ folder (p00..p14)
├── checkpoints/                     # Persistent checkpoints & resume states
├── reports/                         # Stats, plots, evaluation & CPU benchmark JSONs
└── exports/                         # Final ARGUS_GazeNet_Trained_Export.zip for local PC
```

---

## 3. Step-by-Step Colab Execution

1. Upload `ARGUS_GazeNet_Colab.zip` and `notebooks/ARGUS_GazeNet_Colab_Complete.ipynb` (also included inside the ZIP) to Google Colab / Google Drive.
2. In Colab: **Runtime -> Change runtime type -> T4 GPU** (or available GPU) -> **Save**.
3. Run **CELL 1 through CELL 19 sequentially** (`Runtime -> Run all`, or step-by-step).
4. If the Colab runtime disconnects mid-training, re-run Cells 1–4 and re-run **CELL 12** (`--resume` automatically continues from Drive's `argus_gazenet_resume_state.pt`).

---

## 4. Local NRL_ARGUS Integration After Training

1. Download `/MyDrive/NRL_ARGUS_COLAB/exports/ARGUS_GazeNet_Trained_Export.zip` to your local machine.
2. Extract `argus_gazenet_best.pt` and `argus_gazenet_best.onnx` into `models/gaze_net/` inside `NRL_Project`.
3. Evaluate locally or run the shared-webcam cursor UI (`scripts/run_gaze_cursor.py`).
