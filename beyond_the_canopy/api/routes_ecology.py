"""Ecological intelligence, external biodiversity connectors, and provenance routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.connectors.ebird import EBirdConnector
from beyond_the_canopy.connectors.gbif import GBIFConnector
from beyond_the_canopy.connectors.inaturalist import INaturalistConnector
from beyond_the_canopy.connectors.xenocanto import XenoCantoConnector
from beyond_the_canopy.db.database import get_db
from beyond_the_canopy.db.models import DataProvenance, ExternalSourceRecord, Species
from beyond_the_canopy.intelligence.biogeography import analyze_species_biogeography
from beyond_the_canopy.intelligence.ecology import analyze_ecological_risks, build_ecological_map_data

router = APIRouter(tags=["ecology_and_connectors"])


def _get_connectors() -> dict[str, Any]:
    s = get_settings()
    return {
        "gbif": GBIFConnector(enabled=s.enable_gbif),
        "inaturalist": INaturalistConnector(enabled=s.enable_inaturalist),
        "xenocanto": XenoCantoConnector(enabled=s.enable_xenocanto),
        "ebird": EBirdConnector(enabled=s.enable_ebird),
    }


@router.get("/api/ecology/map")
def get_ecological_map(public_view: bool = True, session: Session = Depends(get_db)) -> dict[str, Any]:
    # Enforce coordinate masking unless explicitly running in local debug mode
    effective_public_view = True if not get_settings().debug else public_view
    return build_ecological_map_data(session=session, public_view=effective_public_view)


@router.get("/api/ecology/species-lookup")
def lookup_species_biogeography(
    name: str,
    latitude: float | None = None,
    longitude: float | None = None,
    habitat: str | None = None,
) -> dict[str, Any]:
    res = analyze_species_biogeography(
        common_name=name,
        scientific_name=name,
        latitude=latitude,
        longitude=longitude,
        observed_habitat=habitat,
    )
    if res is None:
        raise HTTPException(
            status_code=404,
            detail=f"Species '{name}' not in local reference bank; try searching GBIF/iNaturalist below.",
        )
    return res


@router.post("/api/ecology/risks/analyze")
def run_risk_analysis(session: Session = Depends(get_db)) -> dict[str, Any]:
    events = analyze_ecological_risks(session=session)
    session.commit()
    return {
        "detected_count": len(events),
        "events": events,
        "scientific_policy": "Environmental risk indicators are generated only from recorded statistical anomalies or verified evidence, never from missing data.",
    }


@router.get("/api/species")
def list_species(session: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = session.execute(select(Species).order_by(Species.common_name.asc())).scalars().all()
    return [
        {
            "id": r.id,
            "common_name": r.common_name,
            "scientific_name": r.scientific_name,
            "conservation_status": r.conservation_status,
            "is_sensitive": r.is_sensitive,
            "typical_habitats": r.typical_habitats,
        }
        for r in rows
    ]


@router.get("/api/connectors/status")
def connectors_status(session: Session = Depends(get_db)) -> dict[str, Any]:
    conns = _get_connectors()
    out: dict[str, Any] = {}
    for name, conn in conns.items():
        cached_count = len(
            session.execute(
                select(ExternalSourceRecord).where(ExternalSourceRecord.provider == name)
            ).scalars().all()
        )
        out[name] = {"enabled": conn.enabled, "cached_records": cached_count}
    return out


@router.get("/api/connectors/{provider}/search")
def search_connector(
    provider: str,
    q: str,
    limit: int = 10,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    conns = _get_connectors()
    if provider not in conns:
        raise HTTPException(status_code=404, detail=f"Unknown connector '{provider}'.")
    res = conns[provider].search(session=session, query=q, limit=min(limit, 25))
    session.commit()
    return res


@router.get("/api/provenance")
def list_provenance(limit: int = 100, session: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = session.execute(
        select(DataProvenance).order_by(DataProvenance.recorded_at.desc()).limit(min(limit, 300))
    ).scalars().all()
    return [
        {
            "id": r.id,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "source_name": r.source_name,
            "original_uri": r.original_uri,
            "licence": r.licence,
            "attribution": r.attribution,
            "transformations": r.transformations,
            "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
        }
        for r in rows
    ]
