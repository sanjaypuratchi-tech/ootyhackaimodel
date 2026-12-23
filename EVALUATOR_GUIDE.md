# AI Evaluator & Verification Guide — Beyond the Canopy (V2)

This repository is structured for automated AI evaluation as well as human field use.

## 1. One-Command Verification
```bash
python scripts/verify_all.py
```
Runs the full automated test suite (Acceptance Tests A–L + V2 & Ghost Population Tests 1–30), verifies secret hygiene, validates CAL/BLIND zero-leakage and 30-unit MILP constraints, and exports `evaluation/reports/automated_evaluator_summary.json`.

## 2. Evaluate Any External Dataset (Format-Agnostic CLI)
```bash
python evaluate_dataset.py --input <ANY_FOLDER_OR_FILE> --output evaluation_output
```
Accepts unstructured folders or files (JPG/PNG/TIFF, WAV/FLAC/MP3/M4A, Thermal TIFF, sensor CSVs, CSV/JSON/JSONL/SQLite metadata) without requiring class folders.

## 3. Live API Audit Endpoint
Start the server (`python run.py` or `./run.ps1` / `./run.sh`) and query:
- `GET /api/system/evaluator-report` — Complete machine-readable audit of loaded models, supported formats, Ghost Population validation & MILP plan, offline health, and active-learning governance.
- `GET /api/ghost/summary` — Data-quality audit, CAL/BLIND split manifest, 5-fold site-grouped CAL CV metrics vs naive baseline, firmware F1→F2 calibration, regional sampling-bias discrepancies, and 30-unit MILP site selection.
- `GET /docs` — Interactive OpenAPI schema.

## 4. Scientific Integrity Guarantees Verified by Tests
- **No fabricated labels**: Low-confidence or out-of-distribution inputs return `UNIDENTIFIED — ADDITIONAL EVIDENCE REQUIRED` and route to the Unknown Species Research Centre.
- **No BLIND leakage**: All Ghost Population detection & dynamic HMM occupancy parameters are fitted strictly on the 60 CAL sites (`blind_sites_used_in_training: 0`); missing detections remain `NaN` (never silently converted to `0`).
- **No silent model drift**: Human feedback is queued in `active_learning_state.json`; candidate models require passing held-out validation AND explicit approval before promotion, with rollback supported.
- **Hardware honesty**: Single-microphone audio disables spatial TDOA localisation; thermal imagery is isolated from RGB classifiers; exterior photos never claim hidden skull anatomy or internal stomach fullness.
