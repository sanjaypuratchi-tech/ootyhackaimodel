# Beyond the Canopy — System Architecture

## 1. High-Level Layered Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  Web Dashboard (15 views, offline-capable HTML/CSS/Canvas JS)        │
├──────────────────────────────────────────────────────────────────────┤
│  FastAPI REST Layer (observations, research, ecology, sensors, sys)  │
├───────────────┬───────────────────┬──────────────────┬───────────────┤
│ Ingestion &   │ Independent AI    │ Intelligence &   │ External &    │
│ Sensors       │ Model Registry    │ Research Engine  │ Services      │
│ - Discovery   │ - BirdNET Adapter │ - Unknown/OOD    │ - GBIF        │
│ - Canonical   │ - Perch-Hoplite   │ - HDBSCAN Clust. │ - iNaturalist │
│ - SensorEvent │ - OpenSoundscape  │ - Fusion Engine  │ - Xeno-canto  │
│ - CSV Import  │ - Wildlife Vision │ - Ecology & Risk │ - eBird       │
│               │ - Thermal Vision  │ - Evaluation     │ - Adaption    │
│               │                   │                  │ - Backup/Sync │
├───────────────┴───────────────────┴──────────────────┴───────────────┤
│  Persistence: SQLite (24+ normalized tables + WAL) & Local Media     │
│  PersistentVectorStore (batched float32 cosine similarity in SQLite) │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. Database Schema (24 Normalized Tables + Supporting Tables)

Defined in `beyond_the_canopy/db/models.py` with foreign keys and safe pre-migration backups (`beyond_the_canopy/db/database.py`):

- **Taxonomy & Species**: `taxonomy`, `species`
- **Ingestion & Media**: `datasets`, `observations`, `media_assets`, `audio_features`, `image_features`, `thermal_features`
- **Hardware & Telemetry**: `sensor_devices`, `sensor_readings`
- **Inference & Evidence**: `model_registry`, `model_runs`, `predictions`, `evidence_links`
- **Unknown Discovery & Research**: `unknown_observations`, `observation_clusters`, `cluster_members`, `research_cases`, `reviewer_annotations`
- **Ecology, Provenance & Ops**: `ecological_risk_events`, `external_sources`, `data_provenance`, `adaption_experiments`, `backup_history`
- **Supporting**: `embedding_vectors`, `sync_queue`, `schema_migrations`

## 3. Core Scientific & Engineering Guardrails

1. **No Fabricated Species Predictions**: When pretrained weights are unavailable or an input falls outside model coverage, adapters return explicit uncertainty (`unfamiliar_biological_pattern`, `insufficient_evidence`, `environmental_noise`, `low_quality`, `overlapping_signals`, or `sensor_only`).
2. **Modality Integrity**: RGB photography, Near-Infrared (NIR), and Radiometric Thermal imagery are stored and processed separately. Ultrasonic audio (≥96 kHz) preserves its native sample rate. Active sonar/ranging devices are strictly distance telemetry, never animal vocalizations.
3. **Separate Evidence Scores**: Fusion never collapses unrelated signals into a single percentage; it reports `model_confidence`, `novelty`, `data_quality`, `evidence_agreement`, and `ecological_consistency` independently.
4. **Secret Hygiene**: `ADAPTION_API_KEY`, `EBIRD_API_KEY`, and `XENOCANTO_API_KEY` are read solely from backend environment variables and automatically redacted by `SecretRedactingFormatter` in `beyond_the_canopy/logging_config.py`.
