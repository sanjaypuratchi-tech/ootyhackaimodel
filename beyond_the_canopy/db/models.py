"""Normalized SQLAlchemy ORM schema for Beyond the Canopy (24+ core tables)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 1. taxonomy
class Taxonomy(Base):
    __tablename__ = "taxonomy"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    kingdom: Mapped[str | None] = mapped_column(String(120))
    phylum: Mapped[str | None] = mapped_column(String(120))
    class_name: Mapped[str | None] = mapped_column("class", String(120))
    order_name: Mapped[str | None] = mapped_column("order", String(120))
    family: Mapped[str | None] = mapped_column(String(120))
    genus: Mapped[str | None] = mapped_column(String(120))
    species_epithet: Mapped[str | None] = mapped_column(String(120))
    scientific_name: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    gbif_taxon_key: Mapped[int | None] = mapped_column(Integer, index=True)
    inat_taxon_id: Mapped[int | None] = mapped_column(Integer, index=True)
    ebird_species_code: Mapped[str | None] = mapped_column(String(32), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 2. species
class Species(Base):
    __tablename__ = "species"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    taxonomy_id: Mapped[str | None] = mapped_column(ForeignKey("taxonomy.id"), index=True)
    common_name: Mapped[str] = mapped_column(String(255), index=True)
    scientific_name: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    conservation_status: Mapped[str | None] = mapped_column(String(64))
    is_sensitive: Mapped[bool] = mapped_column(Boolean, default=False)
    typical_habitats: Mapped[list[str] | None] = mapped_column(JSON)
    geographic_range: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 3. datasets
class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), index=True)
    root_path: Mapped[str | None] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(String(64), default="local_discovery")
    file_count: Mapped[int] = mapped_column(Integer, default=0)
    formats_detected: Mapped[dict[str, int] | None] = mapped_column(JSON)
    column_mappings: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    quality_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    licence: Mapped[str | None] = mapped_column(String(255))
    attribution: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 4. sensor_devices
class SensorDevice(Base):
    __tablename__ = "sensor_devices"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    sensor_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    sensor_type: Mapped[str] = mapped_column(String(64), index=True)
    device_manufacturer: Mapped[str | None] = mapped_column(String(128))
    device_model: Mapped[str | None] = mapped_column(String(128))
    adapter_name: Mapped[str] = mapped_column(String(64), default="generic_file")
    connection_mode: Mapped[str] = mapped_column(String(64), default="offline_file")
    is_physically_connected: Mapped[bool] = mapped_column(Boolean, default=False)
    sample_rate_hz: Mapped[int | None] = mapped_column(Integer)
    min_frequency_hz: Mapped[float | None] = mapped_column(Float)
    max_frequency_hz: Mapped[float | None] = mapped_column(Float)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    calibration_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(64), default="registered")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 5. observations
class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"), index=True)
    species_id: Mapped[str | None] = mapped_column(ForeignKey("species.id"), index=True)
    sensor_device_id: Mapped[str | None] = mapped_column(ForeignKey("sensor_devices.id"), index=True)
    recording_group_id: Mapped[str | None] = mapped_column(String(128), index=True)
    original_source_file: Mapped[str | None] = mapped_column(Text)
    original_dataset_name: Mapped[str | None] = mapped_column(String(255))
    data_source: Mapped[str] = mapped_column(String(128), default="local_upload")
    species_label: Mapped[str | None] = mapped_column(String(255), index=True)
    scientific_name: Mapped[str | None] = mapped_column(String(255), index=True)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    latitude: Mapped[float | None] = mapped_column(Float, index=True)
    longitude: Mapped[float | None] = mapped_column(Float, index=True)
    habitat: Mapped[str | None] = mapped_column(String(128), index=True)
    modality: Mapped[str] = mapped_column(String(64), index=True)  # audio, image, thermal, sensor, multimodal
    file_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    licence: Mapped[str | None] = mapped_column(String(255))
    attribution: Mapped[str | None] = mapped_column(Text)
    data_quality: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    uncertainty_info: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    extra_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    is_demo_data: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 6. media_assets
class MediaAsset(Base):
    __tablename__ = "media_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    media_type: Mapped[str] = mapped_column(String(64), index=True)  # audio, image_rgb, image_nir, thermal, video
    original_filename: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str | None] = mapped_column(String(128))
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True)
    exif_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 7. audio_features
class AudioFeature(Base):
    __tablename__ = "audio_features"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    media_asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id"), index=True)
    duration_sec: Mapped[float | None] = mapped_column(Float)
    sample_rate_hz: Mapped[int | None] = mapped_column(Integer)
    channels: Mapped[int | None] = mapped_column(Integer)
    is_ultrasonic: Mapped[bool] = mapped_column(Boolean, default=False)
    peak_frequency_hz: Mapped[float | None] = mapped_column(Float)
    spectral_centroid_hz: Mapped[float | None] = mapped_column(Float)
    rms_energy: Mapped[float | None] = mapped_column(Float)
    snr_estimate_db: Mapped[float | None] = mapped_column(Float)
    clipping_ratio: Mapped[float | None] = mapped_column(Float)
    overlapping_signal_score: Mapped[float | None] = mapped_column(Float)
    environmental_noise_score: Mapped[float | None] = mapped_column(Float)
    embedding_ref_id: Mapped[str | None] = mapped_column(String(64), index=True)
    feature_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 8. image_features
class ImageFeature(Base):
    __tablename__ = "image_features"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    media_asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id"), index=True)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    color_mode: Mapped[str | None] = mapped_column(String(32))
    spectrum_type: Mapped[str] = mapped_column(String(32), default="rgb")  # rgb, nir
    blur_score: Mapped[float | None] = mapped_column(Float)
    brightness_score: Mapped[float | None] = mapped_column(Float)
    obstruction_estimate: Mapped[float | None] = mapped_column(Float)
    quality_score: Mapped[float | None] = mapped_column(Float)
    detected_regions: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    embedding_ref_id: Mapped[str | None] = mapped_column(String(64), index=True)
    saliency_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 9. thermal_features
class ThermalFeature(Base):
    __tablename__ = "thermal_features"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    media_asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id"), index=True)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    is_radiometric: Mapped[bool] = mapped_column(Boolean, default=False)
    min_temp_c: Mapped[float | None] = mapped_column(Float)
    max_temp_c: Mapped[float | None] = mapped_column(Float)
    mean_temp_c: Mapped[float | None] = mapped_column(Float)
    hotspot_regions: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    raw_thermal_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 10. sensor_readings
class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str | None] = mapped_column(ForeignKey("observations.id"), index=True)
    sensor_device_id: Mapped[str | None] = mapped_column(ForeignKey("sensor_devices.id"), index=True)
    sensor_id: Mapped[str] = mapped_column(String(128), index=True)
    sensor_type: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    measurement_type: Mapped[str] = mapped_column(String(128), index=True)
    measurement_value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(64))
    sample_rate: Mapped[int | None] = mapped_column(Integer)
    calibration_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    data_source: Mapped[str] = mapped_column(String(128), default="sensor_import")
    quality_status: Mapped[str] = mapped_column(String(64), default="ok")
    is_sample_telemetry: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 11. model_registry
class ModelRegistryRecord(Base):
    __tablename__ = "model_registry"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_name: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    version: Mapped[str] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(64))
    supported_formats: Mapped[list[str] | None] = mapped_column(JSON)
    class_coverage: Mapped[str | None] = mapped_column(Text)
    execution_device: Mapped[str] = mapped_column(String(32), default="cpu")
    is_available: Mapped[bool] = mapped_column(Boolean, default=False)
    is_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    last_health_check: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)
    config_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)


# 12. model_runs
class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(64))
    execution_device: Mapped[str] = mapped_column(String(32), default="cpu")
    fallback_used: Mapped[str | None] = mapped_column(String(255))
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 13. predictions
class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    model_run_id: Mapped[str | None] = mapped_column(ForeignKey("model_runs.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    decision_category: Mapped[str] = mapped_column(
        String(64), index=True
    )  # known_species, unfamiliar_biological_pattern, environmental_noise, ambiguous_signal, low_quality, overlapping_signals, unsupported_input, sensor_only
    candidate_species: Mapped[str | None] = mapped_column(String(255), index=True)
    scientific_name: Mapped[str | None] = mapped_column(String(255))
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0)
    novelty_score: Mapped[float | None] = mapped_column(Float)
    quality_score: Mapped[float | None] = mapped_column(Float)
    evidence_agreement_score: Mapped[float | None] = mapped_column(Float)
    ecological_consistency_score: Mapped[float | None] = mapped_column(Float)
    start_time_sec: Mapped[float | None] = mapped_column(Float)
    end_time_sec: Mapped[float | None] = mapped_column(Float)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, default=False)
    alternatives: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    explanation: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 14. evidence_links
class EvidenceLink(Base):
    __tablename__ = "evidence_links"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    primary_observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    linked_observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    link_reason: Mapped[str] = mapped_column(String(128))  # timestamp_location_match, recording_group_id, similarity_match
    time_delta_sec: Mapped[float | None] = mapped_column(Float)
    distance_m: Mapped[float | None] = mapped_column(Float)
    agreement_status: Mapped[str] = mapped_column(String(64), default="unassessed")
    contribution_weights: Mapped[dict[str, float] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 15. observation_clusters
class ObservationCluster(Base):
    __tablename__ = "observation_clusters"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    cluster_label: Mapped[str] = mapped_column(String(128), index=True)
    modality: Mapped[str] = mapped_column(String(64), index=True)
    algorithm: Mapped[str] = mapped_column(String(64), default="hdbscan")
    member_count: Mapped[int] = mapped_column(Integer, default=0)
    mean_novelty_score: Mapped[float | None] = mapped_column(Float)
    centroid_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(64), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 16. unknown_observations
class UnknownObservation(Base):
    __tablename__ = "unknown_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), unique=True, index=True)
    cluster_id: Mapped[str | None] = mapped_column(ForeignKey("observation_clusters.id"), index=True)
    classification_label: Mapped[str] = mapped_column(
        String(128), default="Potentially unfamiliar biological pattern"
    )
    top_candidates: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    model_scores: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    novelty_score: Mapped[float] = mapped_column(Float, default=0.0)
    model_disagreement_score: Mapped[float] = mapped_column(Float, default=0.0)
    similarity_matches: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    model_versions: Mapped[dict[str, str] | None] = mapped_column(JSON)
    investigation_status: Mapped[str] = mapped_column(String(64), default="NEW", index=True)
    priority_score: Mapped[float] = mapped_column(Float, default=0.5)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 17. cluster_members
class ClusterMember(Base):
    __tablename__ = "cluster_members"
    __table_args__ = (UniqueConstraint("cluster_id", "observation_id", name="uq_cluster_obs"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    cluster_id: Mapped[str] = mapped_column(ForeignKey("observation_clusters.id"), index=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    membership_probability: Mapped[float] = mapped_column(Float, default=1.0)
    distance_to_centroid: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 18. research_cases
class ResearchCase(Base):
    __tablename__ = "research_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    unknown_observation_id: Mapped[str | None] = mapped_column(
        ForeignKey("unknown_observations.id"), index=True
    )
    cluster_id: Mapped[str | None] = mapped_column(ForeignKey("observation_clusters.id"), index=True)
    title: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(
        String(64), default="NEW", index=True
    )  # NEW, AUTOMATICALLY_ANALYSED, GROUPED_INTO_CLUSTER, REQUIRES_HUMAN_REVIEW, REFERENCE_COMPARISON, EXPERT_INVESTIGATION, RESOLVED, STILL_UNIDENTIFIED
    outcome: Mapped[str | None] = mapped_column(String(128))
    priority: Mapped[str] = mapped_column(String(32), default="medium")
    scientific_references: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


# 19. reviewer_annotations
class ReviewerAnnotation(Base):
    __tablename__ = "reviewer_annotations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    research_case_id: Mapped[str] = mapped_column(ForeignKey("research_cases.id"), index=True)
    reviewer_name: Mapped[str] = mapped_column(String(128))
    proposed_outcome: Mapped[str | None] = mapped_column(String(128))
    proposed_species: Mapped[str | None] = mapped_column(String(255))
    notes: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 20. ecological_risk_events
class EcologicalRiskEvent(Base):
    __tablename__ = "ecological_risk_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    event_type: Mapped[str] = mapped_column(String(128), index=True)
    severity: Mapped[str] = mapped_column(String(32), default="low")
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    habitat: Mapped[str | None] = mapped_column(String(128))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_summary: Mapped[str] = mapped_column(Text)
    evidence_records: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(String(128))
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 21. external_sources
class ExternalSourceRecord(Base):
    __tablename__ = "external_sources"
    __table_args__ = (UniqueConstraint("provider", "external_id", name="uq_provider_ext_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    provider: Mapped[str] = mapped_column(String(64), index=True)  # gbif, inaturalist, xenocanto, ebird
    external_id: Mapped[str] = mapped_column(String(128), index=True)
    scientific_name: Mapped[str | None] = mapped_column(String(255), index=True)
    common_name: Mapped[str | None] = mapped_column(String(255))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    licence: Mapped[str | None] = mapped_column(String(255))
    attribution: Mapped[str | None] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    is_scientifically_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 22. data_provenance
class DataProvenance(Base):
    __tablename__ = "data_provenance"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    entity_id: Mapped[str] = mapped_column(String(64), index=True)
    source_name: Mapped[str] = mapped_column(String(128))
    original_uri: Mapped[str | None] = mapped_column(Text)
    licence: Mapped[str | None] = mapped_column(String(255))
    attribution: Mapped[str | None] = mapped_column(Text)
    transformations: Mapped[list[str] | None] = mapped_column(JSON)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# 23. adaption_experiments
class AdaptionExperiment(Base):
    __tablename__ = "adaption_experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    experiment_name: Mapped[str] = mapped_column(String(255))
    external_experiment_id: Mapped[str | None] = mapped_column(String(128), index=True)
    external_dataset_id: Mapped[str | None] = mapped_column(String(128))
    workflow_type: Mapped[str] = mapped_column(String(64))  # adaptive_data, autoscientist, local_fallback
    status: Mapped[str] = mapped_column(String(64), default="created")
    user_upload_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str | None] = mapped_column(String(128))
    config_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    evaluation_results: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


# 24. backup_history
class BackupHistory(Base):
    __tablename__ = "backup_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    backup_path: Mapped[str] = mapped_column(Text)
    backup_type: Mapped[str] = mapped_column(String(64), default="manual")
    sha256_checksum: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    manifest: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    integrity_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# Supporting table: persistent embeddings for vector search (Perch-Hoplite / Vision / Audio)
class EmbeddingVector(Base):
    __tablename__ = "embedding_vectors"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id"), index=True)
    modality: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    dim: Mapped[int] = mapped_column(Integer)
    vector_bytes: Mapped[bytes] = mapped_column(LargeBinary)
    norm: Mapped[float] = mapped_column(Float)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# Supporting table: offline-to-online pending sync queue
class SyncQueueItem(Base):
    __tablename__ = "sync_queue"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    operation_type: Mapped[str] = mapped_column(String(64), index=True)
    target_provider: Mapped[str] = mapped_column(String(64), index=True)
    dedupe_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


Index("ix_obs_lat_lon", Observation.latitude, Observation.longitude)
Index("ix_pred_obs_model", Prediction.observation_id, Prediction.model_name)
