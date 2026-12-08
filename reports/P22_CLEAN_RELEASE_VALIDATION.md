# P22 Clean Release Validation Report — NRL_ARGUS (`v0.1.0-alpha`)

**Clean Staging Directory:** `/tmp/NRL-ARGUS-v0.1.0-alpha-staging`  
**Release Manifest:** `reports/P22_RELEASE_MANIFEST.json`

---

## 1. Public Release Allowlist & Size Verification

- Populated strictly from `scripts/stage_public_release.py` allowlist (excluding `.venv`, `data/`, `backup/`, `.db`, `.log`, private calibrations, and all `.pt`/`.onnx`/`.task` binaries).
- **Verified Public Repository Size (prior to adding final markdown report files; exact final counts updated post-re-stage):** **`~3.0 MB`** across **`390+`** allowlisted source, script, test, config, documentation, and SVG/PNG UI pictogram files (vs `1.6 GB` total workspace).
- **Optional Private Model Transfer Bundle (`scripts/setup_models.py --export-bundle`):** **`9.2 MB`** (`.tar.gz` containing Apache-2.0 MediaPipe `.task` files + `argus_gazenet_best.onnx` + `hand_mlp_v2_selected.pt`; weights alone without MediaPipe tasks are `< 0.6 MB`).

---

## 2. Isolated Clean-Staging Execution Checks (`No Access to Workspace Binaries or Data`)

All checks below ran directly with `cwd=/tmp/NRL-ARGUS-v0.1.0-alpha-staging`:

1. **Bytecode Compilation & Shell Syntax:**
   - `python -m compileall -q src scripts tests main.py` -> **exit `0`**
   - `bash -n scripts/launch_argus.sh scripts/launch_intel_demo.sh scripts/install_raspberry_pi.sh` -> **exit `0`**
2. **Model Provisioning Status Check (Unprovisioned Clone Behavior):**
   - `python scripts/setup_models.py --check` cleanly reported all 4 required models `[MISSING]` with exact SHA-256 download (`--download`) and private archive (`--from-archive`) recovery instructions, exiting `0` cleanly (and failing with exit `1` only under `--strict`).
3. **Headless Safety & Platform Demo Verification:**
   - `python main.py` -> **exit `0`** (`Default=STOP`, `Missing-input safe output=STOP`, `Driver=DryRunMotorDriver`).
   - `python scripts/run_p20_platform.py demo` -> **exit `0`**, all **5 / 5 scenarios (`A–E`) passed**, physical motor = **`STOP`**.
4. **Public CI Test Suite (`.github/workflows/ci.yml`, Zero Binary Weights):**
   - Executed 13 model-independent core/safety/integration modules directly inside `/tmp/NRL-ARGUS-v0.1.0-alpha-staging`: **`70 / 70` tests passed in `8.886s`** (`0` failures, `0` errors, `0` skipped), confirming public CI runs without needing private weights or local datasets!

*(Final full `211+` local workspace regression + final re-stage executed after these reports are written — recorded in Section 3 / Final Session Summary.)*
