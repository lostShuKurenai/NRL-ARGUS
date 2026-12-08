# ARGUS Reach AI Model Catalog

| Model Slot / File | Task & Architecture | Params / Size | Measured Performance & Provenance | Status |
| --- | --- | ---: | --- | --- |
| `gazenet_ds_cnn_onnx` (`models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx`) | Gaze estimation (`64x96` L/R eyes + `8D` geom -> `[yaw, pitch]`) DS-CNN FP32 ONNX | `97,146` / `420,446 B` | SHA-256 `78fe9393...`; MPIIFaceGaze test `5.1002°`; Ryzen 5 (`2t`) `1.569 ms`; live `p001` 16-pt screen RMSE `0.1170` (`H=0.0850`, `V=0.0804`) | **PRIMARY PRODUCTION BASELINE** |
| `gazenet_mobilenetv3_onnx` (`models/gaze_net/mobilenetv3_full/argus_gazenet_best.onnx`) | Gaze estimation MobileNetV3 FP32 ONNX | `1,048,162` / `4,251,248 B` | SHA-256 `31a4ce68...`; MPIIFaceGaze test `6.652°`; Ryzen 5 (`2t`) `2.453 ms` | **ALTERNATIVE CANDIDATE** |
| `gazenet_v4` (`exports/ARGUS_GazeNet_V4_Colab.zip`) | Dual-eye cross-attention + uncertainty + distillation (`ARGUSGazeNetV4`) | `205,960` | Local CPU `--smoke-test` verified (`loss=0.2849`); awaiting Google Colab GPU training | **COLAB TRAINING READY** |
| `gazenet_v3` (`models/gaze_net_v3/argus_gazenet_v3_bounded_exp.pt`) | Bounded SE-DS-CNN experimental | `95,446` / `408 KB` | Bounded `2,250` split `8.9181°` test | **EXPERIMENTAL (UNPROMOTED)** |
| **Hand V2** (`models/hand_v2/hand_mlp_v2_selected.pt`) | `104D` isotropic flex/geom MLP (7-class `v2_7class`) | `22,151` / `95,721 B` | SHA-256 `0a899e32...`; `p001` held-out `s06` `91.00%` acc / `0.9101` F1; Ryzen 5 `0.0986 ms` | **PRIMARY HAND BACKEND (Single-user)** |
| Hand V3 Exp (`models/hand_v3/hand_mlp_v3_exp.pt`) | `104D` MLP (`v3_exp`) | — | `p001` dev `s05` `88.00%` (`s06` untouched) | **EXPERIMENTAL (UNPROMOTED)** |
| `TinyHandTemporalTCN` (`src/hand/motion_v4.py`) | `1D` temporal CNN `(B, T, 63)` | Lightweight | CPU `0.1787 ms` / 8-frame window (untrained prototype) | **RESEARCH PROTOTYPE** |
| `ReachExperimentalTracker` (`src/hand/reach_vocabulary.py`) | Geometry classifier (`p16_reach_experimental_vocab_v1`) | Rule-based | Deterministic geometry + 2.0s Three-Finger unlock guard | **EXPERIMENTAL (SEPARATE VOCAB)** |
| `PoseHeuristicFallDetector` / `RepetitiveMotionAnalyzer` (`src/reach/watch.py`) | Experimental Watch pose & oscillation heuristics | Rule-based | Replay-verified only; **NOT clinical diagnosis** | **EXPERIMENTAL / SIMULATED** |
| MediaPipe Tasks (`face_landmarker.task`, `hand_landmarker.task`) | Landmark extraction | Stock `.task` | Integrated (`478` face/iris + `21` hand landmarks) | **ACTIVE PREPROCESSOR** |
