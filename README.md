# Beyond the Canopy

**Autonomous Multimodal Biodiversity Intelligence, Recognition & Unknown Species Discovery Platform**
*Built for OOTY HACKS 2026 — Mission 02 (The Summit Expedition)*

Beyond the Canopy is a local-first, offline-capable, GPU-accelerated wildlife intelligence platform that analyses wildlife photography, bioacoustic recordings, radiometric thermal imagery, hardware sensor telemetry, and ecological metadata — identifying known species, rejecting environmental noise, discovering unfamiliar biological patterns via unsupervised clustering, and routing unusual observations to an **Unknown Species Research Centre**.

---

## Architecture Overview

```mermaid
flowchart LR
    U[Any Dataset / Upload<br/>JPG, PNG, TIFF, WAV, FLAC, MP3,<br/>Thermal TIFF, CSV/JSON/SQLite] --> ING[Universal Ingestion &<br/>Canonical Schema]
    ING --> V[Vision Adapter<br/>YOLOv8n + BioCLIP ToL-10M<br/>+ OpenCLIP ViT-B-16]
    ING --> A[Bioacoustic Adapter<br/>LAION-CLAP + PANNs CNN14<br/>+ BirdNET + scikit-maad]
    ING --> T[Thermal Adapter<br/>16-bit Radiometric<br/>Hotspot Analysis]
    ING --> S[Sensor Framework<br/>Ultrasonic / Env / GPS / Sonar]
    V & A & T & S --> FUS[Modality-Aware Fusion<br/>5 Separate Scores]
    V & A --> OOD[Open-Set OOD Engine<br/>FAISS + PyOD ECOD<br/>UMAP + HDBSCAN]
    OOD --> RC[Unknown Species<br/>Research Centre]
    RC --> AD[Adaption Labs / Local<br/>Active Learning Export]
    FUS --> ECO[Ecological Intelligence<br/>Coordinate Masking & Risk Map]
```

---

## Quickstart (Portable — Single Folder, Zero Hardcoded Paths)

### 1. Install Dependencies (Python 3.10+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Beyond the Canopy — V2 (Web Portal + Ghost Population + AI Evaluator)

```bash
# Windows PowerShell: .\run.ps1  |  Linux/macOS: ./run.sh  |  Cross-platform:
python run.py
```

Open **http://127.0.0.1:8000** (or **http://127.0.0.1:8000/docs** for OpenAPI).

### 3. Ghost Population Bonus Mission (100% Offline)

- **API**: `POST /api/ghost/run`, `POST /api/ghost/upload-zip`, `GET /api/ghost/summary`, `GET /api/ghost/cal-blind-split`, `GET /api/ghost/occupancy`, `GET /api/ghost/sampling-bias`, `POST /api/ghost/optimise`.
- **Measured 5-Fold Site-Grouped CAL Cross-Validation (0 BLIND sites leaked)**:
  - **Dynamic Occupancy HMM AUROC**: `0.9483` (vs. Naive Raw Detection Baseline `0.8903`, **+0.0580**)
  - **Brier Score**: `0.0899` | **Macro F1**: `0.8787` | **Calibration ECE**: `0.0413`
  - **Firmware F1→F2 Bias**: False-positive rate more than doubled under F2, creating a misleading naive increase in `SOUTH` (`+0.0232`) while true bias-corrected occupancy declined (`-0.0395`).
  - **30-Unit Field Verification Plan (SciPy HiGHS MILP)**: `25 sites` selected (`NORTH: 10, CENTRAL: 6, SOUTH: 9`), exact budget `30 / 30`, all regional constraints satisfied.

### 4. Evaluate ANY Arbitrary Dataset via CLI (Format-Agnostic)

The evaluator accepts **any folder or file** (nested or flat, with or without class folders, mixing images, audio, thermal TIFFs, sensor CSVs, and CSV/JSON/JSONL/SQLite metadata):

```bash
python evaluate_dataset.py --input path/to/any_dataset --output evaluation_output
```

Outputs generated automatically:
- `evaluation_output/evaluation_report.json` — Summary, clustering stats, and full classification/open-set metrics (Accuracy, Macro F1, Calibration ECE, Unknown-Class AUROC/FPR/FNR) when ground-truth labels are discovered.
- `evaluation_output/predictions.csv` — Per-file species prediction, scientific name, confidence, novelty, quality, and review flag.
- `evaluation_output/dataset_manifest.json` — Recursive format inventory, inferred column mappings, and duplicate file detection.

### 5. Run Automated Verification Suite (28 Tests)

```bash
pytest -v
```

### 6. Containerized Deployment (Docker)

```bash
docker build -t beyond-the-canopy .
docker run -p 8000:8000 beyond-the-canopy
```

---

## Where Adaption Labs Is Used (and Security Design)

- **Role**: Adaption Labs ([adaption_service.py](beyond_the_canopy/services/adaption_service.py)) is integrated as an **optional, approval-gated active-learning and AutoScientist experiment service** — NOT as the real-time inference engine.
- **Why**: Real-time wildlife recognition runs 100% locally and offline using **BioCLIP + YOLOv8n + PANNs CNN14**. Human-verified cases from the **Unknown Species Research Centre** can be exported via `GET /api/system/adaption/export-dataset` (JSONL) and submitted to Adaption Labs only when `user_upload_approved=True` and `ADAPTION_API_KEY` is configured in a private `.env` file (excluded from Git via `.gitignore`).
- **Offline / No-Key Fallback**: When `ADAPTION_API_KEY` is unset or offline mode is active, all local models, clustering, fusion, and dashboard views remain 100% operational.

---

## Key Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layered system design & 24-table normalized SQLite schema
- [docs/MODEL_CARD_AND_EVALUATION.md](docs/MODEL_CARD_AND_EVALUATION.md) — Scientific methodology, open-set math & OOTY HACKS 2026 rubric alignment
- [docs/DATASET_PROVENANCE_MANIFEST.json](docs/DATASET_PROVENANCE_MANIFEST.json) — Attribution & licence tracking manifest
