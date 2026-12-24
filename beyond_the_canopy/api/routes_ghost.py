"""Ghost Population Bonus Mission API routes (100% offline-capable)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from beyond_the_canopy.ghost_population.cleaning import clean_and_validate_ghost_datasets
from beyond_the_canopy.ghost_population.discovery import analyze_ghost_population_trends
from beyond_the_canopy.ghost_population.occupancy import run_multi_season_occupancy_pipeline
from beyond_the_canopy.ghost_population.optimiser import optimize_field_verification_sites

router = APIRouter(prefix="/api/ghost", tags=["ghost_population"])

BASE_DIR = Path("data/ghost_population")
RAW_DIR = BASE_DIR / "raw"
PROC_DIR = BASE_DIR / "processed"
MAN_DIR = BASE_DIR / "manifests"
REP_DIR = BASE_DIR / "reports"


class OptimiseRequest(BaseModel):
    budget: float = 30.0
    min_per_region: int = 2
    prefer_blind_weight: float = 1.25


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Ghost Population artifact not generated yet ({path.name}). Call POST /api/ghost/run first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _find_ghost_archive() -> Path | None:
    """Locate the Ghost Population ZIP archive in portable workspace, data, env, or Downloads directories."""
    import os

    search_dirs: list[Path] = [
        BASE_DIR,
        Path.cwd(),
        Path.cwd() / "datasets",
        Path.home() / "Downloads",
    ]
    env_zip = os.getenv("BTC_GHOST_ZIP", "").strip()
    if env_zip and Path(env_zip).exists():
        return Path(env_zip)
    for d in search_dirs:
        if not d.exists():
            continue
        for pattern in ("*GHOST*.zip", "*ghost*.zip", "*.zip"):
            zips = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            for zp in zips:
                try:
                    import zipfile

                    with zipfile.ZipFile(zp, "r") as zf:
                        names = [Path(n).name.lower() for n in zf.namelist()]
                        if "sites.csv" in names and "detector_outputs.csv" in names:
                            return zp
                except Exception:
                    continue
    return None


@router.post("/upload-zip")
async def upload_and_run_ghost_zip(
    file: UploadFile = File(...),
    budget: float = 30.0,
    min_per_region: int = 2,
) -> dict[str, Any]:
    """Upload PS2_THE_GHOST_POPULATION_Datasets_Final.zip directly from the UI and run the full offline pipeline."""
    fname = file.filename or "ghost_population.zip"
    if not fname.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip archive containing the Ghost Population CSVs.")
    content = await file.read()
    if not content or len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Archive is empty or exceeds 100 MB limit.")
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    saved_zip = BASE_DIR / "uploaded_ghost_dataset.zip"
    saved_zip.write_bytes(content)
    try:
        ds = clean_and_validate_ghost_datasets(
            raw_dir=RAW_DIR, processed_dir=PROC_DIR, manifest_dir=MAN_DIR, archive_path=saved_zip
        )
        occ = run_multi_season_occupancy_pipeline(ds, reports_dir=REP_DIR)
        bias = analyze_ghost_population_trends(occ.predictions, reports_dir=REP_DIR)
        plan = optimize_field_verification_sites(
            occ.predictions, ds.sites, budget=budget, min_per_region=min_per_region, reports_dir=REP_DIR
        )
        return {
            "status": "completed",
            "offline_capable": True,
            "cal_validation_report": occ.cal_cv_report,
            "field_verification_plan": plan,
            "sampling_bias_summary": {"regional_summary": bias["regional_summary"]},
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/run")
def run_full_ghost_population_pipeline(budget: float = 30.0, min_per_region: int = 2) -> dict[str, Any]:
    """Execute full offline Ghost Population cleaning, dynamic occupancy HMM, bias discovery & MILP optimisation."""
    try:
        archive: Path | None = None if (RAW_DIR / "sites.csv").exists() else _find_ghost_archive()
        ds = clean_and_validate_ghost_datasets(
            raw_dir=RAW_DIR, processed_dir=PROC_DIR, manifest_dir=MAN_DIR, archive_path=archive
        )
        occ = run_multi_season_occupancy_pipeline(ds, reports_dir=REP_DIR)
        bias = analyze_ghost_population_trends(occ.predictions, reports_dir=REP_DIR)
        plan = optimize_field_verification_sites(
            occ.predictions, ds.sites, budget=budget, min_per_region=min_per_region, reports_dir=REP_DIR
        )
        return {
            "status": "completed",
            "offline_capable": True,
            "quality_report": ds.quality_report,
            "split_manifest": ds.split_manifest,
            "cal_validation_report": occ.cal_cv_report,
            "sampling_bias_summary": {
                "summary_counts": bias["summary_counts"],
                "disagreement_species_regions": bias["disagreement_species_regions"],
                "regional_summary": bias["regional_summary"],
            },
            "field_verification_plan": plan,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/summary")
def get_ghost_summary() -> dict[str, Any]:
    """Return cached Ghost Population reports instantaneously for dashboard & AI evaluators."""
    return {
        "offline_capable": True,
        "quality_report": _read_json(MAN_DIR / "data_quality_report.json"),
        "split_manifest": _read_json(MAN_DIR / "cal_blind_split.json"),
        "cal_validation_report": _read_json(REP_DIR / "cal_validation_report.json"),
        "sampling_bias_report": _read_json(REP_DIR / "sampling_bias_report.json"),
        "field_verification_plan": _read_json(REP_DIR / "field_verification_plan.json"),
    }


@router.get("/cal-blind-split")
def get_cal_blind_split() -> dict[str, Any]:
    return _read_json(MAN_DIR / "cal_blind_split.json")


@router.get("/sampling-bias")
def get_sampling_bias() -> dict[str, Any]:
    return _read_json(REP_DIR / "sampling_bias_report.json")


@router.get("/occupancy")
def get_occupancy_predictions(
    split: str | None = None,
    region: str | None = None,
    species_id: str | None = None,
    site_id: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    csv_path = REP_DIR / "occupancy_predictions_all.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Occupancy predictions not yet computed.")
    df = pd.read_csv(csv_path)
    if split:
        df = df[df["split"].str.upper() == split.upper()]
    if region:
        df = df[df["region"].str.upper() == region.upper()]
    if species_id:
        df = df[df["species_id"].str.upper() == species_id.upper()]
    if site_id:
        df = df[df["site_id"].str.upper() == site_id.upper()]
    return {
        "total_matching_rows": int(len(df)),
        "returned_rows": int(min(len(df), limit)),
        "blind_truth_labels_included": False,
        "records": df.head(min(limit, 1000)).to_dict(orient="records"),
    }


@router.post("/optimise")
def run_field_optimisation(payload: OptimiseRequest) -> dict[str, Any]:
    occ_csv = REP_DIR / "occupancy_predictions_all.csv"
    sites_csv = PROC_DIR / "sites_clean.csv"
    if not occ_csv.exists() or not sites_csv.exists():
        raise HTTPException(status_code=404, detail="Run POST /api/ghost/run before optimising sites.")
    occ_df = pd.read_csv(occ_csv)
    sites_df = pd.read_csv(sites_csv)
    return optimize_field_verification_sites(
        predictions_df=occ_df,
        sites_df=sites_df,
        budget=payload.budget,
        min_per_region=payload.min_per_region,
        prefer_blind_weight=payload.prefer_blind_weight,
        reports_dir=REP_DIR,
    )
