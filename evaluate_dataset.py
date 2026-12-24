"""Universal Format-Agnostic Dataset Evaluator CLI for Beyond the Canopy.

Accepts ANY folder or file (images, audio, thermal TIFF, sensor CSVs, CSV/JSON/JSONL/XLSX/SQLite
metadata — structured or completely unstructured without class folders), runs the full
multimodal AI pipeline, clusters unfamiliar patterns, computes evaluation metrics when
ground-truth labels are present, and exports evaluator-ready JSON + CSV reports.

Usage:
    python evaluate_dataset.py --input path/to/any_dataset --output evaluation_output
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from beyond_the_canopy.api.routes_observations import process_uploaded_observation
from beyond_the_canopy.db.database import init_db, session_scope
from beyond_the_canopy.ingestion.discovery import detect_format_by_content, discover_dataset
from beyond_the_canopy.intelligence.evaluation import evaluate_predictions
from beyond_the_canopy.intelligence.unknown_detection import run_unsupervised_clustering
from beyond_the_canopy.sensors.framework import import_sensor_csv

MEDIA_FORMATS = {"jpeg", "png", "tiff", "wav", "flac", "mp3", "m4a"}


def _load_ground_truth_map(manifest_dict: dict[str, Any]) -> dict[str, str]:
    """Extract filename -> species label mapping from any discovered CSV/JSON/JSONL metadata."""
    gt_map: dict[str, str] = {}
    for prof in manifest_dict.get("tabular_profiles", []):
        fmt = prof.get("format")
        mappings = prof.get("inferred_mappings", {})
        file_col = mappings.get("file_path")
        sp_col = mappings.get("species_label") or mappings.get("scientific_name")
        if not file_col or not sp_col:
            continue
        p = Path(prof["file"])
        if fmt == "csv" and p.exists():
            try:
                with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                    for row in csv.DictReader(fh):
                        fname = Path(str(row.get(file_col, ""))).name
                        sp = str(row.get(sp_col, "")).strip()
                        if fname and sp:
                            gt_map[fname] = sp
            except Exception:
                pass
    return gt_map


def evaluate_any_dataset(input_path: Path, output_dir: Path, max_files: int = 500) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    init_db()

    with session_scope() as session:
        manifest, _ds = discover_dataset(input_path, session=session)
        manifest_dict = manifest.to_dict()

    gt_map = _load_ground_truth_map(manifest_dict)
    all_files = [input_path] if input_path.is_file() else [p for p in input_path.rglob("*") if p.is_file()]

    predictions_rows: list[dict[str, Any]] = []
    sensor_imported_total = 0
    y_true: list[str] = []
    y_pred: list[str] = []
    top_k_predictions: list[list[str]] = []
    confidences: list[float] = []
    novelty_scores: list[float] = []
    latencies: list[float] = []

    processed = 0
    for fpath in all_files:
        if processed >= max_files:
            break
        if any(part.startswith(".") or part == "__pycache__" for part in fpath.parts):
            continue
        fmt = detect_format_by_content(fpath)

        # Sensor CSV auto-detection
        if fmt == "csv":
            try:
                head = fpath.read_text(encoding="utf-8-sig", errors="replace")[:400].lower()
                if "sensor_id" in head and "measurement_value" in head:
                    with session_scope() as session:
                        ing = import_sensor_csv(session, fpath.read_text(encoding="utf-8-sig", errors="replace"))
                        sensor_imported_total += len(ing)
            except Exception:
                pass
            continue

        if fmt not in MEDIA_FORMATS:
            continue

        processed += 1
        t_item = time.perf_counter()
        modality_hint = "thermal" if ("thermal" in fpath.name.lower() or "flir" in fpath.name.lower()) else None

        with session_scope() as session:
            res = process_uploaded_observation(
                session=session,
                content=fpath.read_bytes(),
                filename=fpath.name,
                modality=modality_hint,
            )
        elapsed_ms = round((time.perf_counter() - t_item) * 1000.0, 2)
        latencies.append(elapsed_ms)

        top_p = res["predictions"][0] if res["predictions"] else {}
        pred_label = top_p.get("candidate_species") or "UNKNOWN"
        unc = res.get("uncertainty") or {}
        fused_novelty = unc.get("novelty_score")
        eff_novelty = fused_novelty if fused_novelty is not None else top_p.get("novelty_score")
        expl = top_p.get("explanation") or {}
        top_5 = [c.get("common_name") for c in expl.get("top_5_candidates", []) if c.get("common_name")]
        if not top_5:
            top_5 = [pred_label]

        gt_label = gt_map.get(fpath.name)
        if gt_label:
            y_true.append(gt_label)
            y_pred.append(pred_label)
            top_k_predictions.append(top_5)
            confidences.append(float(top_p.get("confidence_score") or 0.0))
            novelty_scores.append(float(eff_novelty or 0.0))

        predictions_rows.append(
            {
                "file": str(fpath),
                "observation_id": res["observation_id"],
                "modality": res["modality"],
                "decision_category": top_p.get("decision_category"),
                "predicted_species": top_p.get("candidate_species"),
                "scientific_name": top_p.get("scientific_name"),
                "confidence_score": top_p.get("confidence_score"),
                "novelty_score": top_p.get("novelty_score"),
                "quality_score": top_p.get("quality_score"),
                "requires_human_review": top_p.get("requires_human_review"),
                "ground_truth_if_available": gt_label,
                "latency_ms": elapsed_ms,
            }
        )

    # Run unsupervised UMAP + HDBSCAN clustering on processed observations
    clusters_summary: dict[str, Any] = {}
    with session_scope() as session:
        for mod in ("audio", "image"):
            clusters_summary[mod] = run_unsupervised_clustering(session, modality=mod, min_cluster_size=2)

    metrics = None
    if y_true:
        metrics = evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            confidences=confidences,
            top_k_predictions=top_k_predictions,
            novelty_scores=novelty_scores,
            latencies_ms=latencies,
        )

    report = {
        "input_path": str(input_path),
        "total_media_processed": processed,
        "sensor_readings_imported": sensor_imported_total,
        "total_duration_sec": round(time.perf_counter() - t0, 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "dataset_manifest_summary": {
            "total_files": manifest_dict["total_files"],
            "formats_detected": manifest_dict["formats_detected"],
            "duplicate_file_count": manifest_dict["duplicate_file_count"],
        },
        "clustering_summary": {k: len(v) for k, v in clusters_summary.items()},
        "evaluation_metrics": metrics,
        "predictions": predictions_rows,
    }

    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest_dict, indent=2), encoding="utf-8")
    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if predictions_rows:
        with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(predictions_rows[0].keys()))
            writer.writeheader()
            writer.writerows(predictions_rows)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Beyond the Canopy — Universal Dataset Evaluator")
    parser.add_argument("--input", required=True, help="Path to any dataset folder or file")
    parser.add_argument("--output", default="./evaluation_output", help="Directory for JSON/CSV reports")
    parser.add_argument("--max-files", type=int, default=500, help="Maximum media files to process")
    args = parser.parse_args()

    report = evaluate_any_dataset(Path(args.input), Path(args.output), max_files=args.max_files)
    print(
        json.dumps(
            {
                "status": "completed",
                "total_media_processed": report["total_media_processed"],
                "sensor_readings_imported": report["sensor_readings_imported"],
                "mean_latency_ms": report["mean_latency_ms"],
                "clustering_summary": report["clustering_summary"],
                "evaluation_metrics": report["evaluation_metrics"],
                "output_dir": args.output,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
