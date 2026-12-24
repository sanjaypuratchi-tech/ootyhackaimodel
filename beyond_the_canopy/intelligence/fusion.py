"""Modality-aware multimodal evidence fusion engine.

Matches observations strictly via explicit recording_group_id OR configurable
time + geographic distance tolerances. Never combines unrelated files merely
because they share a directory. Preserves separate scores for confidence,
novelty, data quality, evidence agreement, and ecological consistency.
"""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import EvidenceLink, Observation, Prediction
from beyond_the_canopy.intelligence.biogeography import analyze_species_biogeography

_NON_PREDICTIVE_CATEGORIES = {"sensor_only", "embedding_extracted"}


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def find_matchable_observations(
    session: Session,
    primary: Observation,
    time_tolerance_sec: int | None = None,
    distance_tolerance_m: float | None = None,
) -> list[tuple[Observation, str, float | None, float | None]]:
    """Find other observations that genuinely match by recording_group_id or time+location."""
    settings = get_settings()
    t_tol = time_tolerance_sec if time_tolerance_sec is not None else settings.fusion_time_tolerance_sec
    d_tol = distance_tolerance_m if distance_tolerance_m is not None else settings.fusion_distance_tolerance_m

    others = session.execute(
        select(Observation).where(Observation.id != primary.id)
    ).scalars().all()

    matched: list[tuple[Observation, str, float | None, float | None]] = []
    for other in others:
        if primary.recording_group_id and other.recording_group_id == primary.recording_group_id:
            t_delta = (
                abs((primary.observed_at - other.observed_at).total_seconds())
                if primary.observed_at and other.observed_at
                else None
            )
            dist = (
                haversine_meters(primary.latitude, primary.longitude, other.latitude, other.longitude)
                if None not in (primary.latitude, primary.longitude, other.latitude, other.longitude)
                else None
            )
            matched.append((other, "recording_group_id", t_delta, dist))
            continue

        if (
            primary.observed_at
            and other.observed_at
            and None not in (primary.latitude, primary.longitude, other.latitude, other.longitude)
        ):
            t_delta = abs((primary.observed_at - other.observed_at).total_seconds())
            dist = haversine_meters(primary.latitude, primary.longitude, other.latitude, other.longitude)
            if t_delta <= t_tol and dist <= d_tol:
                matched.append((other, "timestamp_location_match", round(t_delta, 2), round(dist, 2)))

    return matched


def fuse_observations(
    session: Session,
    primary_observation_id: str,
    time_tolerance_sec: int | None = None,
    distance_tolerance_m: float | None = None,
) -> dict[str, Any]:
    """Run modality-aware evidence fusion for an observation and its reliably matched peers."""
    primary = session.get(Observation, primary_observation_id)
    if primary is None:
        raise ValueError(f"Observation '{primary_observation_id}' not found.")

    matches = find_matchable_observations(
        session=session,
        primary=primary,
        time_tolerance_sec=time_tolerance_sec,
        distance_tolerance_m=distance_tolerance_m,
    )

    all_obs = [primary] + [m[0] for m in matches]
    obs_ids = [o.id for o in all_obs]
    preds = session.execute(
        select(Prediction).where(Prediction.observation_id.in_(obs_ids))
    ).scalars().all()

    modalities_present = sorted({o.modality for o in all_obs})
    expected_modalities = ["audio", "image", "thermal", "sensor"]
    missing_modalities = [m for m in expected_modalities if m not in modalities_present]

    # Separate evidence per modality
    modality_outputs: dict[str, list[dict[str, Any]]] = {}
    species_votes: dict[str, list[float]] = {}
    confidences: list[float] = []
    novelties: list[float] = []
    qualities: list[float] = []

    species_sci: dict[str, str | None] = {}
    modality_qualities: dict[str, list[float]] = {}
    obs_by_id = {o.id: o for o in all_obs}
    for p in preds:
        mod = obs_by_id[p.observation_id].modality
        modality_outputs.setdefault(mod, []).append(
            {
                "observation_id": p.observation_id,
                "model_name": p.model_name,
                "decision_category": p.decision_category,
                "candidate_species": p.candidate_species,
                "scientific_name": p.scientific_name,
                "confidence_score": p.confidence_score,
                "novelty_score": p.novelty_score,
                "quality_score": p.quality_score,
            }
        )
        if p.decision_category not in _NON_PREDICTIVE_CATEGORIES:
            confidences.append(p.confidence_score)
            if p.novelty_score is not None:
                novelties.append(p.novelty_score)
            if p.quality_score is not None:
                qualities.append(p.quality_score)
                modality_qualities.setdefault(mod, []).append(p.quality_score)
            if p.candidate_species:
                species_votes.setdefault(p.candidate_species, []).append(p.confidence_score)
                if p.scientific_name and p.candidate_species not in species_sci:
                    species_sci[p.candidate_species] = p.scientific_name

    # Agreement & conflict detection across modalities
    conflicts: list[str] = []
    if len(species_votes) > 1:
        conflicts.append(
            f"Conflicting species candidates across modalities/models: {sorted(species_votes.keys())}"
        )
        agreement_score = round(1.0 / len(species_votes), 4)
        agreement_status = "conflict_detected"
    elif len(species_votes) == 1 and len(modalities_present) > 1:
        agreement_score = 1.0
        agreement_status = "multi_modality_agreement"
    elif len(modalities_present) == 1:
        agreement_score = 0.5
        agreement_status = "single_modality_only"
    else:
        agreement_score = 0.75
        agreement_status = "consistent_no_conflict"

    top_species = None
    if species_votes:
        top_species = max(species_votes.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[0]

    # Ecological consistency grounded in biogeographic range & habitat verification
    lat_obs = next((o.latitude for o in all_obs if o.latitude is not None and o.longitude is not None), None)
    lon_obs = next((o.longitude for o in all_obs if o.latitude is not None and o.longitude is not None), None)
    hab_obs = next((o.habitat for o in all_obs if o.habitat), None)
    has_location = lat_obs is not None and lon_obs is not None
    has_habitat = bool(hab_obs)
    ecological_consistency: float | None = None
    if top_species and (has_location or has_habitat):
        bio = analyze_species_biogeography(
            common_name=top_species,
            scientific_name=species_sci.get(top_species),
            latitude=lat_obs,
            longitude=lon_obs,
            observed_habitat=hab_obs,
        )
        if bio is not None:
            status_scores = {
                "native_to_area": 0.95,
                "migratory_or_range_edge": 0.70,
                "outside_natural_range": 0.25,
            }
            base_eco = status_scores.get(str(bio.get("location_status")), 0.75)
            hab_match = bio.get("habitat_match")
            if hab_match is True:
                base_eco = min(1.0, base_eco + 0.05)
            elif hab_match is False:
                base_eco = max(0.10, base_eco - 0.15)
            ecological_consistency = round(base_eco, 4)
    if ecological_consistency is None:
        if has_location and has_habitat:
            ecological_consistency = 0.85
        elif has_location or has_habitat:
            ecological_consistency = 0.65

    # Quality-weighted modality contribution weights (uniform fallback when quality unavailable)
    raw_weights = {
        m: (sum(modality_qualities[m]) / len(modality_qualities[m]) if modality_qualities.get(m) else 0.5)
        for m in modalities_present
    }
    w_sum = sum(raw_weights.values()) or 1.0
    contribution_weights = {m: round(w / w_sum, 4) for m, w in raw_weights.items()}

    # Persist EvidenceLinks for matched peers
    for peer, reason, t_delta, dist in matches:
        existing_link = session.execute(
            select(EvidenceLink).where(
                EvidenceLink.primary_observation_id == primary.id,
                EvidenceLink.linked_observation_id == peer.id,
            )
        ).scalar_one_or_none()
        if existing_link is None:
            session.add(
                EvidenceLink(
                    primary_observation_id=primary.id,
                    linked_observation_id=peer.id,
                    link_reason=reason,
                    time_delta_sec=t_delta,
                    distance_m=dist,
                    agreement_status=agreement_status,
                    contribution_weights=contribution_weights,
                )
            )
    session.flush()

    return {
        "primary_observation_id": primary.id,
        "matched_observation_ids": [m[0].id for m in matches],
        "match_details": [
            {
                "observation_id": m[0].id,
                "modality": m[0].modality,
                "link_reason": m[1],
                "time_delta_sec": m[2],
                "distance_m": m[3],
            }
            for m in matches
        ],
        "modalities_present": modalities_present,
        "missing_modalities": missing_modalities,
        "modality_contribution_weights": contribution_weights,
        "top_candidate_species": top_species,
        "conflicts": conflicts,
        "agreement_status": agreement_status,
        "scores": {
            "model_confidence": round(max(confidences), 4) if confidences else 0.0,
            "novelty": round(max(novelties), 4) if novelties else None,
            "data_quality": round(sum(qualities) / len(qualities), 4) if qualities else None,
            "evidence_agreement": agreement_score,
            "ecological_consistency": ecological_consistency,
        },
        "individual_modality_outputs": modality_outputs,
        "requires_human_review": bool(conflicts) or (top_species is None and primary.modality != "sensor"),
    }
