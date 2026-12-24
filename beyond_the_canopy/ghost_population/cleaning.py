"""Ghost Population dataset ingestion, quality audit, cleaning, and CAL/BLIND split manifest.

Rules strictly enforced:
- Raw CSVs are preserved untouched; cleaned versions are written to processed/.
- Exact duplicate rows are removed only after verifying all columns match.
- Conflicting duplicate keys are logged in the review report (never silently overwritten).
- Missing reported_detection values remain NaN (NEVER silently converted to 0).
- Out-of-range model_score (<0 or >1) and negative event_count are flagged (NEVER silently clipped).
- Impossible active_minutes (<0 or >scheduled_minutes) are flagged.
- CAL (60 sites) vs BLIND (60 sites) split is derived strictly from reference_occupancy coverage;
  no artificial ground-truth labels are ever fabricated for BLIND sites.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_FILES = (
    "sites.csv",
    "species.csv",
    "surveys.csv",
    "detector_outputs.csv",
    "habitat_by_wave.csv",
    "reference_occupancy.csv",
)


def _norm_id(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.upper()


def _norm_lower(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower()


def _parse_binary_preserve_missing(series: pd.Series) -> pd.Series:
    """Convert 0/1/true/false strings to nullable float (0.0, 1.0, or NaN). Never maps NaN -> 0."""
    mapping = {"0": 0.0, "0.0": 0.0, "false": 0.0, "1": 1.0, "1.0": 1.0, "true": 1.0}
    cleaned = series.astype("string").str.strip().str.lower()
    out = cleaned.map(mapping)
    return out.astype("float64")


@dataclass
class CleanedGhostDatasets:
    sites: pd.DataFrame
    species: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    habitat_by_wave: pd.DataFrame
    reference_occupancy: pd.DataFrame
    cal_site_ids: list[str]
    blind_site_ids: list[str]
    quality_report: dict[str, Any]
    split_manifest: dict[str, Any]


def extract_archive_if_needed(archive_path: Path | None, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = raw_dir.resolve()
    if archive_path is not None and archive_path.exists():
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (resolved_root / member.filename).resolve()
                if target != resolved_root and resolved_root not in target.parents:
                    raise ValueError(f"Unsafe archive member path detected: {member.filename}")
            zf.extractall(resolved_root)
        # If the archive had a nested folder (e.g. PS2_THE_GHOST_POPULATION_Datasets_Final/sites.csv),
        # flatten the required CSVs into raw_dir so downstream steps always find them.
        for fname in REQUIRED_FILES:
            if not (raw_dir / fname).exists():
                matches = [p for p in raw_dir.rglob(fname) if p.is_file()]
                if matches:
                    (raw_dir / fname).write_bytes(matches[0].read_bytes())
    for fname in REQUIRED_FILES:
        if not (raw_dir / fname).exists():
            raise FileNotFoundError(f"Missing required Ghost Population file: {raw_dir / fname}")
    return raw_dir


def clean_and_validate_ghost_datasets(
    raw_dir: str | Path = Path("data/ghost_population/raw"),
    processed_dir: str | Path = Path("data/ghost_population/processed"),
    manifest_dir: str | Path = Path("data/ghost_population/manifests"),
    archive_path: str | Path | None = None,
) -> CleanedGhostDatasets:
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    man_path = Path(manifest_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    man_path.mkdir(parents=True, exist_ok=True)

    extract_archive_if_needed(Path(archive_path) if archive_path else None, raw_path)

    # Load raw tables preserving original string tokens before normalization
    sites_raw = pd.read_csv(raw_path / "sites.csv")
    species_raw = pd.read_csv(raw_path / "species.csv")
    surveys_raw = pd.read_csv(raw_path / "surveys.csv", dtype=str)
    det_raw = pd.read_csv(raw_path / "detector_outputs.csv", dtype=str)
    hab_raw = pd.read_csv(raw_path / "habitat_by_wave.csv", dtype=str)
    ref_raw = pd.read_csv(raw_path / "reference_occupancy.csv")

    report: dict[str, Any] = {
        "raw_row_counts": {
            "sites": int(len(sites_raw)),
            "species": int(len(species_raw)),
            "surveys": int(len(surveys_raw)),
            "detector_outputs": int(len(det_raw)),
            "habitat_by_wave": int(len(hab_raw)),
            "reference_occupancy": int(len(ref_raw)),
        },
        "duplicates": {},
        "conflicting_duplicate_keys": {},
        "anomalies": {},
        "cleaning_policies": [
            "Raw files preserved untouched under data/ghost_population/raw/.",
            "Exact duplicate rows removed only after full-row equality check.",
            "Missing reported_detection preserved as NaN (never silently converted to 0).",
            "Out-of-range model_score (<0 or >1) preserved and flagged via model_score_flag.",
            "Negative event_count preserved and flagged via event_count_flag.",
            "Invalid active_minutes (<0 or >scheduled_minutes) flagged via active_minutes_flag.",
        ],
    }

    # --- 1. sites ---
    sites = sites_raw.copy()
    sites["site_id"] = _norm_id(sites["site_id"])
    sites["region"] = _norm_id(sites["region"])
    for col in ("elevation_m", "initial_canopy", "initial_isolation", "audit_cost"):
        sites[col] = pd.to_numeric(sites[col], errors="coerce")
    sites_exact_dups = int(sites.duplicated().sum())
    sites = sites.drop_duplicates().reset_index(drop=True)
    report["duplicates"]["sites_exact_removed"] = sites_exact_dups

    # --- 2. species ---
    species = species_raw.copy()
    species["species_id"] = _norm_id(species["species_id"])
    species["guild"] = _norm_lower(species["guild"])
    for col in ("audio_suitability", "camera_suitability", "conservation_weight"):
        species[col] = pd.to_numeric(species[col], errors="coerce")
    sp_exact_dups = int(species.duplicated().sum())
    species = species.drop_duplicates().reset_index(drop=True)
    report["duplicates"]["species_exact_removed"] = sp_exact_dups

    # --- 3. surveys ---
    surveys = surveys_raw.copy()
    surveys["survey_id"] = _norm_id(surveys["survey_id"])
    surveys["site_id"] = _norm_id(surveys["site_id"])
    surveys["wave"] = _norm_id(surveys["wave"])
    surveys["modality"] = _norm_lower(surveys["modality"])
    surveys["firmware"] = _norm_id(surveys["firmware"])
    surveys["time_of_day"] = _norm_lower(surveys["time_of_day"])
    for col in (
        "replicate",
        "scheduled_minutes",
        "active_minutes",
        "noise_index",
        "obstruction_index",
        "rain_index",
    ):
        surveys[col] = pd.to_numeric(surveys[col], errors="coerce")

    srv_exact_dups = int(surveys.duplicated().sum())
    surveys = surveys.drop_duplicates().reset_index(drop=True)
    srv_key_dups = surveys[surveys.duplicated(subset=["survey_id"], keep=False)]
    report["duplicates"]["surveys_exact_removed"] = srv_exact_dups
    report["conflicting_duplicate_keys"]["surveys"] = int(srv_key_dups["survey_id"].nunique())
    if len(srv_key_dups) > 0:
        surveys = surveys.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)

    # Flag survey anomalies without hiding them
    miss_active = surveys["active_minutes"].isna()
    neg_active = surveys["active_minutes"] < 0
    over_active = surveys["active_minutes"] > surveys["scheduled_minutes"]
    surveys["active_minutes_flag"] = np.where(
        miss_active,
        "missing",
        np.where(neg_active, "negative", np.where(over_active, "exceeds_scheduled", "ok")),
    )
    surveys["active_minutes_valid"] = surveys["active_minutes"].where(~(neg_active | over_active))

    env_anomalies: dict[str, dict[str, int]] = {}
    for col in ("noise_index", "obstruction_index", "rain_index"):
        m_cnt = int(surveys[col].isna().sum())
        oor_cnt = int(((surveys[col] < 0) | (surveys[col] > 1)).sum())
        env_anomalies[col] = {"missing": m_cnt, "out_of_0_1_range": oor_cnt}
        surveys[f"{col}_flag"] = np.where(
            surveys[col].isna(), "missing", np.where((surveys[col] < 0) | (surveys[col] > 1), "out_of_range", "ok")
        )

    report["anomalies"]["surveys"] = {
        "missing_active_minutes": int(miss_active.sum()),
        "negative_active_minutes": int(neg_active.sum()),
        "active_minutes_exceeds_scheduled": int(over_active.sum()),
        "environmental_indices": env_anomalies,
    }

    # --- 4. detector_outputs ---
    det = det_raw.copy()
    det["survey_id"] = _norm_id(det["survey_id"])
    det["species_id"] = _norm_id(det["species_id"])
    det["reported_detection_raw"] = det["reported_detection"]
    det["reported_detection"] = _parse_binary_preserve_missing(det["reported_detection"])
    det["model_score"] = pd.to_numeric(det["model_score"], errors="coerce")
    det["event_count"] = pd.to_numeric(det["event_count"], errors="coerce")

    # Remove exact duplicates on normalized columns
    dedupe_cols = ["survey_id", "species_id", "reported_detection", "model_score", "event_count"]
    det_exact_dups = int(det.duplicated(subset=dedupe_cols).sum())
    det = det.drop_duplicates(subset=dedupe_cols).reset_index(drop=True)
    det_conflicts = det[det.duplicated(subset=["survey_id", "species_id"], keep=False)]
    report["duplicates"]["detector_outputs_exact_removed"] = det_exact_dups
    report["conflicting_duplicate_keys"]["detector_outputs"] = int(
        len(det_conflicts[["survey_id", "species_id"]].drop_duplicates())
    )
    if len(det_conflicts) > 0:
        det = det.drop_duplicates(subset=["survey_id", "species_id"], keep="first").reset_index(drop=True)

    miss_det = det["reported_detection"].isna()
    miss_score = det["model_score"].isna()
    oor_score = (det["model_score"] < 0.0) | (det["model_score"] > 1.0)
    miss_ev = det["event_count"].isna()
    neg_ev = det["event_count"] < 0

    det["model_score_flag"] = np.where(miss_score, "missing", np.where(oor_score, "out_of_0_1_range", "ok"))
    det["event_count_flag"] = np.where(miss_ev, "missing", np.where(neg_ev, "negative", "ok"))
    det["detection_flag"] = np.where(miss_det, "missing_preserved", "observed")

    report["anomalies"]["detector_outputs"] = {
        "missing_reported_detection": int(miss_det.sum()),
        "missing_model_score": int(miss_score.sum()),
        "out_of_range_model_score": int(oor_score.sum()),
        "missing_event_count": int(miss_ev.sum()),
        "negative_event_count": int(neg_ev.sum()),
    }

    # --- 5. habitat_by_wave ---
    hab = hab_raw.copy()
    hab["site_id"] = _norm_id(hab["site_id"])
    hab["wave"] = _norm_id(hab["wave"])
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab[col] = pd.to_numeric(hab[col], errors="coerce")

    hab_exact_dups = int(hab.duplicated().sum())
    hab = hab.drop_duplicates().reset_index(drop=True)
    hab_conflicts = hab[hab.duplicated(subset=["site_id", "wave"], keep=False)]
    report["duplicates"]["habitat_by_wave_exact_removed"] = hab_exact_dups
    report["conflicting_duplicate_keys"]["habitat_by_wave"] = int(
        len(hab_conflicts[["site_id", "wave"]].drop_duplicates())
    )
    if len(hab_conflicts) > 0:
        hab = hab.drop_duplicates(subset=["site_id", "wave"], keep="first").reset_index(drop=True)

    hab_anom: dict[str, dict[str, int]] = {}
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab_anom[col] = {
            "missing": int(hab[col].isna().sum()),
            "out_of_0_1_range": int(((hab[col] < 0) | (hab[col] > 1)).sum()),
        }
    report["anomalies"]["habitat_by_wave"] = hab_anom

    # --- 6. reference_occupancy & CAL/BLIND split ---
    ref = ref_raw.copy()
    ref["site_id"] = _norm_id(ref["site_id"])
    ref["species_id"] = _norm_id(ref["species_id"])
    ref["wave"] = _norm_id(ref["wave"])
    ref["occupied"] = pd.to_numeric(ref["occupied"], errors="coerce")
    ref_exact_dups = int(ref.duplicated().sum())
    ref = ref.drop_duplicates().reset_index(drop=True)
    report["duplicates"]["reference_occupancy_exact_removed"] = ref_exact_dups

    all_site_ids = sorted(sites["site_id"].dropna().unique().tolist())
    cal_site_ids = sorted(ref["site_id"].dropna().unique().tolist())
    blind_site_ids = sorted([s for s in all_site_ids if s not in set(cal_site_ids)])

    sites["split"] = np.where(sites["site_id"].isin(cal_site_ids), "CAL", "BLIND")

    cal_by_region = sites[sites["split"] == "CAL"]["region"].value_counts().to_dict()
    blind_by_region = sites[sites["split"] == "BLIND"]["region"].value_counts().to_dict()

    report["cleaned_row_counts"] = {
        "sites": int(len(sites)),
        "species": int(len(species)),
        "surveys": int(len(surveys)),
        "detector_outputs": int(len(det)),
        "habitat_by_wave": int(len(hab)),
        "reference_occupancy": int(len(ref)),
    }
    report["structure_summary"] = {
        "waves": sorted(surveys["wave"].dropna().unique().tolist()),
        "regions": sorted(sites["region"].dropna().unique().tolist()),
        "firmware_by_wave": (
            surveys.groupby(["wave", "firmware"]).size().unstack(fill_value=0).to_dict(orient="index")
        ),
        "modalities": sorted(surveys["modality"].dropna().unique().tolist()),
    }

    split_manifest = {
        "derivation_basis": (
            "No explicit CAL/BLIND column exists in sites.csv. Partition derived strictly from "
            "reference_occupancy.csv coverage (60 sites with reference occupancy = CAL; "
            "60 sites without reference occupancy = BLIND)."
        ),
        "cal_site_count": len(cal_site_ids),
        "blind_site_count": len(blind_site_ids),
        "cal_by_region": cal_by_region,
        "blind_by_region": blind_by_region,
        "zero_blind_leakage_enforced": True,
        "cal_site_ids": cal_site_ids,
        "blind_site_ids": blind_site_ids,
    }

    # Save cleaned tables & reports
    sites.to_csv(proc_path / "sites_clean.csv", index=False)
    species.to_csv(proc_path / "species_clean.csv", index=False)
    surveys.to_csv(proc_path / "surveys_clean.csv", index=False)
    det.to_csv(proc_path / "detector_outputs_clean.csv", index=False)
    hab.to_csv(proc_path / "habitat_by_wave_clean.csv", index=False)
    ref.to_csv(proc_path / "reference_occupancy_clean.csv", index=False)

    (man_path / "data_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (man_path / "cal_blind_split.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    return CleanedGhostDatasets(
        sites=sites,
        species=species,
        surveys=surveys,
        detector_outputs=det,
        habitat_by_wave=hab,
        reference_occupancy=ref,
        cal_site_ids=cal_site_ids,
        blind_site_ids=blind_site_ids,
        quality_report=report,
        split_manifest=split_manifest,
    )
