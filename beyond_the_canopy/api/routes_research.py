"""Unknown Species Research Centre, clustering, and Perch-Hoplite similarity search routes."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.database import get_db
from beyond_the_canopy.db.models import (
    ClusterMember,
    EmbeddingVector,
    Observation,
    ObservationCluster,
    Prediction,
    ResearchCase,
    ReviewerAnnotation,
    UnknownObservation,
)
from beyond_the_canopy.db.vector_store import PersistentVectorStore
from beyond_the_canopy.intelligence.ecology import (
    get_sensitive_species_sets,
    is_observation_sensitive,
    mask_sensitive_coordinates,
)
from beyond_the_canopy.intelligence.unknown_detection import (
    CASE_LIFECYCLE,
    VALID_OUTCOMES,
    run_unsupervised_clustering,
    update_research_case,
)

router = APIRouter(prefix="/api/research", tags=["research_centre"])


class CaseUpdateRequest(BaseModel):
    status: str | None = None
    outcome: str | None = None
    reviewer_name: str | None = None
    notes: str | None = None
    proposed_species: str | None = None


class ClusterRequest(BaseModel):
    modality: str = "audio"
    min_cluster_size: int = 2
    distance_threshold: float = 0.35


@router.get("/cases")
def list_research_cases(status: str | None = None, session: Session = Depends(get_db)) -> dict[str, Any]:
    stmt = select(ResearchCase).order_by(ResearchCase.created_at.desc())
    if status:
        stmt = stmt.where(ResearchCase.status == status)
    cases = session.execute(stmt).scalars().all()

    sensitive_sci, sensitive_common = get_sensitive_species_sets(session)
    items: list[dict[str, Any]] = []
    for c in cases:
        unk = session.get(UnknownObservation, c.unknown_observation_id) if c.unknown_observation_id else None
        obs = session.get(Observation, unk.observation_id) if unk else None
        obs_preds = (
            session.execute(select(Prediction).where(Prediction.observation_id == obs.id)).scalars().all()
            if obs
            else []
        )
        is_sens = is_observation_sensitive(obs, obs_preds, sensitive_sci, sensitive_common) if obs else False
        lat, lon, masked = (
            mask_sensitive_coordinates(obs.latitude, obs.longitude, is_sens, public_view=True)
            if obs
            else (None, None, False)
        )
        anns = session.execute(
            select(ReviewerAnnotation).where(ReviewerAnnotation.research_case_id == c.id)
        ).scalars().all()

        items.append(
            {
                "id": c.id,
                "title": c.title,
                "status": c.status,
                "outcome": c.outcome,
                "priority": c.priority,
                "cluster_id": c.cluster_id,
                "summary": c.summary,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "unknown_observation": {
                    "id": unk.id,
                    "observation_id": unk.observation_id,
                    "classification_label": unk.classification_label,
                    "novelty_score": unk.novelty_score,
                    "model_disagreement_score": unk.model_disagreement_score,
                    "top_candidates": unk.top_candidates,
                    "similarity_matches": unk.similarity_matches,
                    "model_versions": unk.model_versions,
                    "priority_score": unk.priority_score,
                }
                if unk
                else None,
                "observation_context": {
                    "modality": obs.modality,
                    "original_source_file": obs.original_source_file,
                    "habitat": obs.habitat,
                    "latitude": lat,
                    "longitude": lon,
                    "coordinates_masked": masked,
                    "observed_at": obs.observed_at.isoformat() if obs.observed_at else None,
                }
                if obs
                else None,
                "annotations": [
                    {
                        "id": a.id,
                        "reviewer_name": a.reviewer_name,
                        "proposed_outcome": a.proposed_outcome,
                        "proposed_species": a.proposed_species,
                        "notes": a.notes,
                        "created_at": a.created_at.isoformat() if a.created_at else None,
                    }
                    for a in anns
                ],
            }
        )

    return {
        "lifecycle_states": CASE_LIFECYCLE,
        "valid_outcomes": sorted(VALID_OUTCOMES),
        "cases": items,
    }


@router.patch("/cases/{case_id}")
def patch_research_case(
    case_id: str,
    payload: CaseUpdateRequest,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        case = update_research_case(
            session=session,
            case_id=case_id,
            status=payload.status,
            outcome=payload.outcome,
            reviewer_name=payload.reviewer_name,
            notes=payload.notes,
            proposed_species=payload.proposed_species,
        )
        session.commit()
        return {
            "id": case.id,
            "status": case.status,
            "outcome": case.outcome,
            "updated_at": case.updated_at.isoformat() if case.updated_at else None,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/cluster")
def trigger_clustering(payload: ClusterRequest, session: Session = Depends(get_db)) -> dict[str, Any]:
    clusters = run_unsupervised_clustering(
        session=session,
        modality=payload.modality,
        min_cluster_size=payload.min_cluster_size,
        distance_threshold=payload.distance_threshold,
    )
    session.commit()
    return {"modality": payload.modality, "clusters_created": len(clusters), "clusters": clusters}


@router.get("/clusters")
def list_clusters(session: Session = Depends(get_db)) -> list[dict[str, Any]]:
    clusters = session.execute(
        select(ObservationCluster).order_by(ObservationCluster.created_at.desc())
    ).scalars().all()
    out: list[dict[str, Any]] = []
    for cl in clusters:
        members = session.execute(
            select(ClusterMember).where(ClusterMember.cluster_id == cl.id)
        ).scalars().all()
        out.append(
            {
                "id": cl.id,
                "cluster_label": cl.cluster_label,
                "modality": cl.modality,
                "algorithm": cl.algorithm,
                "member_count": cl.member_count,
                "mean_novelty_score": cl.mean_novelty_score,
                "members": [
                    {
                        "observation_id": m.observation_id,
                        "membership_probability": m.membership_probability,
                        "distance_to_centroid": m.distance_to_centroid,
                    }
                    for m in members
                ],
            }
        )
    return out


@router.get("/similarity/{observation_id}")
def query_similar_observations(
    observation_id: str,
    top_k: int = 10,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    vec_rec = session.execute(
        select(EmbeddingVector).where(EmbeddingVector.observation_id == observation_id)
    ).scalars().first()
    if vec_rec is None:
        raise HTTPException(status_code=404, detail="No stored embedding found for this observation.")

    query_vec = np.frombuffer(vec_rec.vector_bytes, dtype=np.float32)
    matches = PersistentVectorStore().search_similar(
        session=session,
        query_vector=query_vec,
        modality=vec_rec.modality,
        top_k=top_k,
        exclude_observation_id=observation_id,
    )
    return {
        "query_observation_id": observation_id,
        "modality": vec_rec.modality,
        "model_name": vec_rec.model_name,
        "matches": [
            {
                "observation_id": m.observation_id,
                "similarity": m.similarity,
                "distance": m.distance,
                "model_name": m.model_name,
                "metadata": m.metadata,
            }
            for m in matches
        ],
    }
