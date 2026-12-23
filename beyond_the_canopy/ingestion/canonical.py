"""Canonical observation schema and flexible modality-independent ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import DataProvenance, MediaAsset, Observation
from beyond_the_canopy.storage.media_store import LocalMediaStorage, StoredMedia


class CanonicalObservationInput(BaseModel):
    original_source_file: str | None = None
    original_dataset_name: str | None = None
    data_source: str = "local_upload"
    species_label: str | None = None
    scientific_name: str | None = None
    observed_at: datetime | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    habitat: str | None = None
    sensor_device_id: str | None = None
    recording_group_id: str | None = None
    modality: str = "unknown"
    licence: str | None = None
    attribution: str | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)
    is_demo_data: bool = False


def create_canonical_observation(
    session: Session,
    payload: CanonicalObservationInput,
    media_bytes: bytes | None = None,
    media_filename: str | None = None,
    media_type: str | None = None,
    storage: LocalMediaStorage | None = None,
    exif_metadata: dict[str, Any] | None = None,
) -> tuple[Observation, MediaAsset | None]:
    """Create a canonical Observation (and optional MediaAsset) regardless of missing metadata."""
    stored: StoredMedia | None = None
    if media_bytes is not None and media_filename:
        store = storage or LocalMediaStorage()
        stored = store.save_bytes(media_bytes, media_filename, category=payload.modality)

    missing_fields: list[str] = []
    if payload.latitude is None or payload.longitude is None:
        missing_fields.append("coordinates")
    if not payload.habitat:
        missing_fields.append("habitat")
    if not payload.observed_at:
        missing_fields.append("observed_at")
    if not payload.species_label and not payload.scientific_name:
        missing_fields.append("ground_truth_species_label")

    obs = Observation(
        original_source_file=payload.original_source_file or media_filename,
        original_dataset_name=payload.original_dataset_name,
        data_source=payload.data_source,
        species_label=payload.species_label,
        scientific_name=payload.scientific_name,
        observed_at=payload.observed_at or datetime.now(timezone.utc),
        latitude=payload.latitude,
        longitude=payload.longitude,
        habitat=payload.habitat,
        sensor_device_id=payload.sensor_device_id,
        recording_group_id=payload.recording_group_id,
        modality=payload.modality,
        file_hash=stored.sha256_hash if stored else None,
        licence=payload.licence,
        attribution=payload.attribution,
        data_quality={"missing_metadata_fields": missing_fields},
        uncertainty_info={"status": "pending_analysis"},
        extra_metadata=payload.extra_metadata,
        is_demo_data=payload.is_demo_data,
    )
    session.add(obs)
    session.flush()

    asset: MediaAsset | None = None
    if stored is not None:
        asset = MediaAsset(
            observation_id=obs.id,
            media_type=media_type or payload.modality,
            original_filename=stored.original_filename,
            storage_key=stored.storage_key,
            mime_type=stored.mime_type,
            file_size_bytes=stored.file_size_bytes,
            sha256_hash=stored.sha256_hash,
            exif_metadata=exif_metadata or {},
        )
        session.add(asset)
        session.flush()

    session.add(
        DataProvenance(
            entity_type="observation",
            entity_id=obs.id,
            source_name=payload.data_source,
            original_uri=payload.original_source_file or (stored.storage_key if stored else None),
            licence=payload.licence,
            attribution=payload.attribution,
            transformations=["canonical_ingestion"],
        )
    )
    session.flush()
    return obs, asset
