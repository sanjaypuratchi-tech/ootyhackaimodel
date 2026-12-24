"""Observation upload, modality-independent local inference, spectrogram, and fusion routes."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from beyond_the_canopy.audio.atomic_pipeline import extract_audio_segment_wav_bytes, run_atomic_audio_analysis
from beyond_the_canopy.audio.spatial import estimate_spatial_audio_localisation
from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.database import get_db
from beyond_the_canopy.db.models import (
    AudioFeature,
    ClusterMember,
    EmbeddingVector,
    EvidenceLink,
    ImageFeature,
    MediaAsset,
    ModelRun,
    Observation,
    Prediction,
    ResearchCase,
    ThermalFeature,
    UnknownObservation,
)
from beyond_the_canopy.db.vector_store import PersistentVectorStore
from beyond_the_canopy.ingestion.canonical import CanonicalObservationInput, create_canonical_observation
from beyond_the_canopy.ingestion.discovery import extract_image_metadata
from beyond_the_canopy.intelligence.biogeography import analyze_species_biogeography
from beyond_the_canopy.intelligence.ecology import (
    get_sensitive_species_sets,
    is_observation_sensitive,
    mask_sensitive_coordinates,
    strip_gps_from_exif,
)
from beyond_the_canopy.intelligence.fusion import fuse_observations
from beyond_the_canopy.intelligence.unknown_detection import evaluate_unknown_observation
from beyond_the_canopy.models.registry import get_model_registry
from beyond_the_canopy.storage.media_store import LocalMediaStorage
from beyond_the_canopy.video.tracker import process_wildlife_video
from beyond_the_canopy.vision.forensics import run_visual_forensic_analysis

router = APIRouter(prefix="/api/observations", tags=["observations"])

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi"}
MAX_BATCH_FILES = 50


async def _read_upload_bounded(upload: UploadFile, max_bytes: int | None = None) -> bytes:
    """Read an uploaded file in chunks while enforcing the configured maximum byte limit."""
    limit = max_bytes if max_bytes is not None else get_settings().max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {limit // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _infer_modality(filename: str, requested_modality: str | None) -> str:
    if requested_modality and requested_modality.lower() in ("audio", "image", "thermal", "nir"):
        m = requested_modality.lower()
        return "image" if m == "nir" else m
    ext = Path(filename).suffix.lower()
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in IMAGE_EXTS:
        return "image"
    return "unknown"


def process_uploaded_observation(
    session: Session,
    content: bytes,
    filename: str,
    modality: str | None = None,
    spectrum_type: str = "rgb",
    latitude: float | None = None,
    longitude: float | None = None,
    habitat: str | None = None,
    observed_at: datetime | None = None,
    recording_group_id: str | None = None,
    licence: str | None = None,
    attribution: str | None = None,
    is_demo_data: bool = False,
) -> dict[str, Any]:
    resolved_modality = _infer_modality(filename, modality)
    if resolved_modality == "thermal":
        media_type = "thermal"
    elif spectrum_type.lower() == "nir":
        media_type = "image_nir"
    elif resolved_modality == "image":
        media_type = "image_rgb"
    else:
        media_type = resolved_modality

    storage = LocalMediaStorage()
    obs_input = CanonicalObservationInput(
        original_source_file=filename,
        data_source="local_upload",
        observed_at=observed_at,
        latitude=latitude,
        longitude=longitude,
        habitat=habitat,
        recording_group_id=recording_group_id,
        modality=resolved_modality,
        licence=licence,
        attribution=attribution,
        extra_metadata={"spectrum_type": spectrum_type},
        is_demo_data=is_demo_data,
    )
    obs, asset = create_canonical_observation(
        session=session,
        payload=obs_input,
        media_bytes=content,
        media_filename=filename,
        media_type=media_type,
        storage=storage,
    )
    assert asset is not None
    file_path = storage.resolve_path(asset.storage_key)

    # Extract EXIF if image/thermal
    if resolved_modality in ("image", "thermal"):
        img_meta = extract_image_metadata(file_path)
        asset.exif_metadata = img_meta.get("exif", {})

    registry = get_model_registry()
    vstore = PersistentVectorStore()
    saved_predictions: list[Prediction] = []
    model_runs_out: list[dict[str, Any]] = []
    model_versions: dict[str, str] = {}
    primary_embedding = None
    extracted_features: dict[str, Any] = {}
    all_warnings: list[str] = []

    run_meta = {
        "latitude": latitude,
        "longitude": longitude,
        "observed_at": observed_at,
        "habitat": habitat,
        "spectrum_type": spectrum_type,
    }

    if resolved_modality == "audio":
        adapters = [registry.get("birdnet_analyzer"), registry.get("perch_hoplite")]
    elif resolved_modality == "image":
        adapters = [registry.get("wildlife_vision_adapter")]
    elif resolved_modality == "thermal":
        adapters = [registry.get("thermal_vision_adapter")]
    else:
        adapters = []

    for adapter in adapters:
        out = adapter.predict(file_path, metadata=run_meta)
        info = out.model_info
        model_versions[info.model_name] = info.version
        all_warnings.extend(out.warnings)

        mrun = ModelRun(
            observation_id=obs.id,
            model_name=info.model_name,
            model_version=info.version,
            modality=info.modality,
            execution_device=info.execution_device,
            fallback_used=out.fallback_used,
            duration_ms=out.inference_duration_ms,
            status="completed" if not out.errors else "completed_with_warnings",
            error_message="; ".join(out.errors) if out.errors else None,
        )
        session.add(mrun)
        session.flush()
        model_runs_out.append(
            {
                "model_name": info.model_name,
                "version": info.version,
                "modality": info.modality,
                "execution_device": info.execution_device,
                "fallback_used": out.fallback_used,
                "duration_ms": out.inference_duration_ms,
                "warnings": out.warnings,
            }
        )

        # Save embedding (avoid duplicate per observation+model)
        emb_ref_id = None
        if out.embedding is not None:
            vec_rec = vstore.add_embedding(
                session=session,
                observation_id=obs.id,
                modality=resolved_modality,
                model_name=info.model_name,
                model_version=info.version,
                vector=out.embedding,
                metadata={"filename": filename},
            )
            emb_ref_id = vec_rec.id
            if primary_embedding is None:
                primary_embedding = out.embedding

        # Save modality-specific features once
        if resolved_modality == "audio" and info.model_name == "birdnet_analyzer" and out.features:
            extracted_features = out.features
            session.add(
                AudioFeature(
                    media_asset_id=asset.id,
                    duration_sec=out.features.get("duration_sec"),
                    sample_rate_hz=out.features.get("sample_rate_hz"),
                    channels=out.features.get("channels"),
                    is_ultrasonic=bool(out.features.get("is_ultrasonic", False)),
                    peak_frequency_hz=out.features.get("peak_frequency_hz"),
                    spectral_centroid_hz=out.features.get("spectral_centroid_hz"),
                    rms_energy=out.features.get("rms_energy"),
                    snr_estimate_db=out.features.get("snr_estimate_db"),
                    clipping_ratio=out.features.get("clipping_ratio"),
                    overlapping_signal_score=out.features.get("overlapping_signal_score"),
                    environmental_noise_score=out.features.get("environmental_noise_score"),
                    embedding_ref_id=emb_ref_id,
                    feature_summary=out.features,
                )
            )
        elif resolved_modality == "image" and out.features:
            extracted_features = out.features
            session.add(
                ImageFeature(
                    media_asset_id=asset.id,
                    width=out.features.get("width"),
                    height=out.features.get("height"),
                    color_mode=out.features.get("color_mode"),
                    spectrum_type=out.features.get("spectrum_type", spectrum_type),
                    blur_score=out.features.get("blur_score"),
                    brightness_score=out.features.get("brightness_score"),
                    obstruction_estimate=out.features.get("obstruction_estimate"),
                    quality_score=out.features.get("quality_score"),
                    detected_regions=out.features.get("detected_regions"),
                    embedding_ref_id=emb_ref_id,
                    saliency_summary=out.features.get("saliency_summary"),
                )
            )
        elif resolved_modality == "thermal" and out.features:
            extracted_features = out.features
            session.add(
                ThermalFeature(
                    media_asset_id=asset.id,
                    width=out.features.get("width"),
                    height=out.features.get("height"),
                    is_radiometric=bool(out.features.get("is_radiometric", False)),
                    min_temp_c=out.features.get("min_temp_c"),
                    max_temp_c=out.features.get("max_temp_c"),
                    mean_temp_c=out.features.get("mean_temp_c"),
                    hotspot_regions=out.features.get("hotspot_regions"),
                    raw_thermal_metadata=out.features.get("raw_thermal_metadata"),
                )
            )

        for cand in out.predictions:
            pred = Prediction(
                observation_id=obs.id,
                model_run_id=mrun.id,
                model_name=info.model_name,
                decision_category=cand.decision_category,
                candidate_species=cand.candidate_species,
                scientific_name=cand.scientific_name,
                confidence_score=cand.confidence_score,
                novelty_score=cand.novelty_score,
                quality_score=cand.quality_score,
                start_time_sec=cand.start_time_sec,
                end_time_sec=cand.end_time_sec,
                requires_human_review=cand.requires_human_review,
                explanation={
                    **cand.explanation,
                    "source_file": filename,
                    "missing_metadata": obs.data_quality.get("missing_metadata_fields", []) if obs.data_quality else [],
                },
            )
            session.add(pred)
            saved_predictions.append(pred)

    if not adapters:
        pred = Prediction(
            observation_id=obs.id,
            model_name="ingestion_router",
            decision_category="unsupported_input",
            confidence_score=0.0,
            requires_human_review=True,
            explanation={"summary": f"Unsupported file format for '{filename}'. No species label fabricated."},
        )
        session.add(pred)
        saved_predictions.append(pred)

    session.flush()

    unk, case = evaluate_unknown_observation(
        session=session,
        observation=obs,
        predictions=saved_predictions,
        embedding=primary_embedding,
        model_versions=model_versions,
    )
    session.commit()

    biogeography = None
    if saved_predictions:
        top_p = saved_predictions[0]
        if top_p.candidate_species or top_p.scientific_name:
            biogeography = analyze_species_biogeography(
                common_name=top_p.candidate_species,
                scientific_name=top_p.scientific_name,
                latitude=latitude,
                longitude=longitude,
                observed_habitat=habitat,
            )

    return {
        "observation_id": obs.id,
        "modality": obs.modality,
        "media_type": asset.media_type,
        "original_filename": asset.original_filename,
        "sha256_hash": asset.sha256_hash,
        "missing_metadata": (obs.data_quality or {}).get("missing_metadata_fields", []),
        "model_runs": model_runs_out,
        "features": extracted_features,
        "biogeography": biogeography,
        "predictions": [
            {
                "id": p.id,
                "model_name": p.model_name,
                "decision_category": p.decision_category,
                "candidate_species": p.candidate_species,
                "scientific_name": p.scientific_name,
                "confidence_score": p.confidence_score,
                "novelty_score": p.novelty_score,
                "quality_score": p.quality_score,
                "start_time_sec": p.start_time_sec,
                "end_time_sec": p.end_time_sec,
                "requires_human_review": p.requires_human_review,
                "explanation": p.explanation,
            }
            for p in saved_predictions
        ],
        "uncertainty": obs.uncertainty_info,
        "unknown_observation_id": unk.id if unk else None,
        "research_case_id": case.id if case else None,
        "warnings": all_warnings,
    }


@router.post("/upload")
async def upload_observation(
    file: UploadFile = File(...),
    modality: str | None = Form(default=None),
    spectrum_type: str = Form(default="rgb"),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    habitat: str | None = Form(default=None),
    recording_group_id: str | None = Form(default=None),
    licence: str | None = Form(default=None),
    attribution: str | None = Form(default=None),
    is_demo_data: bool = Form(default=False),
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    content = await _read_upload_bounded(file)
    try:
        return process_uploaded_observation(
            session=session,
            content=content,
            filename=file.filename or "upload.bin",
            modality=modality,
            spectrum_type=spectrum_type,
            latitude=latitude,
            longitude=longitude,
            habitat=habitat,
            recording_group_id=recording_group_id,
            licence=licence,
            attribution=attribution,
            is_demo_data=is_demo_data,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/batch")
async def batch_upload_observations(
    files: list[UploadFile] = File(...),
    modality: str | None = Form(default=None),
    habitat: str | None = Form(default=None),
    recording_group_id: str | None = Form(default=None),
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Batch upload limited to {MAX_BATCH_FILES} files per request.")
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for f in files:
        try:
            content = await _read_upload_bounded(f)
            res = process_uploaded_observation(
                session=session,
                content=content,
                filename=f.filename or "upload.bin",
                modality=modality,
                habitat=habitat,
                recording_group_id=recording_group_id,
            )
            results.append(res)
        except Exception as exc:
            errors.append({"filename": f.filename or "unknown", "error": str(exc)})
    return {"processed_count": len(results), "error_count": len(errors), "results": results, "errors": errors}


@router.get("")
def list_observations(
    modality: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    session: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    stmt = select(Observation).order_by(Observation.created_at.desc()).limit(limit)
    if modality:
        stmt = stmt.where(Observation.modality == modality)
    rows = session.execute(stmt).scalars().all()
    sensitive_sci, sensitive_common = get_sensitive_species_sets(session)
    out: list[dict[str, Any]] = []
    for obs in rows:
        preds = session.execute(select(Prediction).where(Prediction.observation_id == obs.id)).scalars().all()
        is_sens = is_observation_sensitive(obs, preds, sensitive_sci, sensitive_common)
        lat, lon, masked = mask_sensitive_coordinates(obs.latitude, obs.longitude, is_sens, public_view=True)
        out.append(
            {
                "id": obs.id,
                "modality": obs.modality,
                "original_source_file": obs.original_source_file,
                "data_source": obs.data_source,
                "species_label": obs.species_label,
                "scientific_name": obs.scientific_name,
                "observed_at": obs.observed_at.isoformat() if obs.observed_at else None,
                "latitude": lat,
                "longitude": lon,
                "coordinates_masked": masked,
                "habitat": obs.habitat,
                "recording_group_id": obs.recording_group_id,
                "licence": obs.licence,
                "attribution": obs.attribution,
                "uncertainty_info": obs.uncertainty_info,
                "is_demo_data": obs.is_demo_data,
                "predictions": [
                    {
                        "model_name": p.model_name,
                        "decision_category": p.decision_category,
                        "candidate_species": p.candidate_species,
                        "confidence_score": p.confidence_score,
                        "novelty_score": p.novelty_score,
                        "quality_score": p.quality_score,
                        "requires_human_review": p.requires_human_review,
                    }
                    for p in preds
                ],
            }
        )
    return out


@router.delete("")
def clear_all_observations(session: Session = Depends(get_db)) -> dict[str, Any]:
    """Clear all observation history and dependent inference records when requested by the user."""
    count = len(session.execute(select(Observation.id)).scalars().all())
    for model_cls in (
        ResearchCase,
        UnknownObservation,
        ClusterMember,
        EvidenceLink,
        EmbeddingVector,
        Prediction,
        ModelRun,
        AudioFeature,
        ImageFeature,
        ThermalFeature,
        MediaAsset,
        Observation,
    ):
        session.execute(delete(model_cls))
    session.commit()
    return {"cleared": True, "deleted_observations": count}


@router.delete("/{observation_id}")
def delete_observation(observation_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    """Discard a single observation and its linked records when the user chooses not to save it."""
    obs = session.get(Observation, observation_id)
    if obs is None:
        raise HTTPException(status_code=404, detail="Observation not found.")
    unk_ids = [
        u.id
        for u in session.execute(
            select(UnknownObservation).where(UnknownObservation.observation_id == observation_id)
        ).scalars().all()
    ]
    if unk_ids:
        session.execute(delete(ResearchCase).where(ResearchCase.unknown_observation_id.in_(unk_ids)))
        session.execute(delete(UnknownObservation).where(UnknownObservation.id.in_(unk_ids)))
    asset_ids = [
        a.id
        for a in session.execute(select(MediaAsset).where(MediaAsset.observation_id == observation_id)).scalars().all()
    ]
    if asset_ids:
        session.execute(delete(AudioFeature).where(AudioFeature.media_asset_id.in_(asset_ids)))
        session.execute(delete(ImageFeature).where(ImageFeature.media_asset_id.in_(asset_ids)))
        session.execute(delete(ThermalFeature).where(ThermalFeature.media_asset_id.in_(asset_ids)))
    session.execute(delete(ClusterMember).where(ClusterMember.observation_id == observation_id))
    session.execute(
        delete(EvidenceLink).where(
            (EvidenceLink.primary_observation_id == observation_id)
            | (EvidenceLink.linked_observation_id == observation_id)
        )
    )
    session.execute(delete(EmbeddingVector).where(EmbeddingVector.observation_id == observation_id))
    session.execute(delete(Prediction).where(Prediction.observation_id == observation_id))
    session.execute(delete(ModelRun).where(ModelRun.observation_id == observation_id))
    session.execute(delete(MediaAsset).where(MediaAsset.observation_id == observation_id))
    session.delete(obs)
    session.commit()
    return {"deleted": True, "observation_id": observation_id}


@router.get("/{observation_id}")
def get_observation_detail(observation_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    obs = session.get(Observation, observation_id)
    if obs is None:
        raise HTTPException(status_code=404, detail="Observation not found.")
    preds = session.execute(select(Prediction).where(Prediction.observation_id == obs.id)).scalars().all()
    assets = session.execute(select(MediaAsset).where(MediaAsset.observation_id == obs.id)).scalars().all()
    sensitive_sci, sensitive_common = get_sensitive_species_sets(session)
    is_sens = is_observation_sensitive(obs, preds, sensitive_sci, sensitive_common)
    lat, lon, masked = mask_sensitive_coordinates(obs.latitude, obs.longitude, is_sens, public_view=True)
    return {
        "id": obs.id,
        "modality": obs.modality,
        "original_source_file": obs.original_source_file,
        "data_source": obs.data_source,
        "observed_at": obs.observed_at.isoformat() if obs.observed_at else None,
        "latitude": lat,
        "longitude": lon,
        "coordinates_masked": masked,
        "habitat": obs.habitat,
        "licence": obs.licence,
        "attribution": obs.attribution,
        "data_quality": obs.data_quality,
        "uncertainty_info": obs.uncertainty_info,
        "extra_metadata": obs.extra_metadata,
        "media_assets": [
            {
                "id": a.id,
                "media_type": a.media_type,
                "original_filename": a.original_filename,
                "sha256_hash": a.sha256_hash,
                "file_size_bytes": a.file_size_bytes,
                "exif_metadata": strip_gps_from_exif(a.exif_metadata) if is_sens else a.exif_metadata,
            }
            for a in assets
        ],
        "predictions": [
            {
                "id": p.id,
                "model_name": p.model_name,
                "decision_category": p.decision_category,
                "candidate_species": p.candidate_species,
                "scientific_name": p.scientific_name,
                "confidence_score": p.confidence_score,
                "novelty_score": p.novelty_score,
                "quality_score": p.quality_score,
                "start_time_sec": p.start_time_sec,
                "end_time_sec": p.end_time_sec,
                "requires_human_review": p.requires_human_review,
                "explanation": p.explanation,
            }
            for p in preds
        ],
    }


@router.get("/{observation_id}/spectrogram")
def get_observation_spectrogram(observation_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    asset = session.execute(
        select(MediaAsset).where(MediaAsset.observation_id == observation_id)
    ).scalar_one_or_none()
    if asset is None:
        raise HTTPException(status_code=404, detail="No media asset found for observation.")
    path = LocalMediaStorage().resolve_path(asset.storage_key)
    opso = get_model_registry().get("opensoundscape")
    return opso.generate_spectrogram_matrix(path)  # type: ignore[attr-defined]


@router.post("/{observation_id}/fuse")
def run_multimodal_fusion(
    observation_id: str,
    time_tolerance_sec: int | None = None,
    distance_tolerance_m: float | None = None,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        res = fuse_observations(
            session=session,
            primary_observation_id=observation_id,
            time_tolerance_sec=time_tolerance_sec,
            distance_tolerance_m=distance_tolerance_m,
        )
        session.commit()
        return res
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/{observation_id}/audio-atomic")
def get_atomic_audio_analysis(observation_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    """24-band frequency decomposition, channel analysis, denoising & biological event segmentation."""
    asset = session.execute(select(MediaAsset).where(MediaAsset.observation_id == observation_id)).scalar_one_or_none()
    if asset is None:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    path = LocalMediaStorage().resolve_path(asset.storage_key)
    return run_atomic_audio_analysis(path)


@router.get("/{observation_id}/audio-segment")
def get_playable_audio_segment(
    observation_id: str,
    start: float = 0.0,
    end: float = 2.0,
    denoised: bool = False,
    session: Session = Depends(get_db),
) -> Response:
    """Return playable WAV clip for an exact spectrogram time interval (original or denoised)."""
    asset = session.execute(select(MediaAsset).where(MediaAsset.observation_id == observation_id)).scalar_one_or_none()
    if asset is None:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    path = LocalMediaStorage().resolve_path(asset.storage_key)
    wav_bytes = extract_audio_segment_wav_bytes(path, start_sec=start, end_sec=end, denoised=denoised)
    return Response(content=wav_bytes, media_type="audio/wav")


@router.get("/{observation_id}/spatial-audio")
def get_spatial_audio_localisation(
    observation_id: str,
    mic_spacing_m: float | None = None,
    calibrated: bool = False,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    """GCC-PHAT TDOA/DOA localisation (strictly disabled if valid multi-mic array geometry is absent)."""
    asset = session.execute(select(MediaAsset).where(MediaAsset.observation_id == observation_id)).scalar_one_or_none()
    if asset is None:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    path = LocalMediaStorage().resolve_path(asset.storage_key)
    return estimate_spatial_audio_localisation(path, mic_spacing_m=mic_spacing_m, array_calibrated=calibrated)


@router.get("/{observation_id}/visual-forensics")
def get_visual_forensics(
    observation_id: str,
    input_modality_hint: str = "exterior_photograph",
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    """25 visual diagnostic representations, source-mapped anatomical patches & cautious body-condition checks."""
    asset = session.execute(select(MediaAsset).where(MediaAsset.observation_id == observation_id)).scalar_one_or_none()
    if asset is None:
        raise HTTPException(status_code=404, detail="Media asset not found.")
    img_feat = session.execute(select(ImageFeature).where(ImageFeature.media_asset_id == asset.id)).scalar_one_or_none()
    bboxes = [r["bbox_norm"] for r in (img_feat.detected_regions or []) if "bbox_norm" in r] if img_feat else None
    path = LocalMediaStorage().resolve_path(asset.storage_key)
    return run_visual_forensic_analysis(path, detected_bboxes=bboxes, input_modality_hint=input_modality_hint)


@router.post("/video")
async def upload_and_track_video(
    file: UploadFile = File(...),
    mode: str = Form(default="efficient"),
    sample_stride: int = Form(default=5),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    habitat: str | None = Form(default=None),
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    """Decode MP4/MOV/AVI video, track multiple animals independently, and return per-track species & ethology timelines."""
    vname = file.filename or "wildlife.mp4"
    if Path(vname).suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Allowed: .mp4, .mov, .avi.")
    if mode not in ("efficient", "detailed", "high_accuracy", "fast"):
        raise HTTPException(status_code=400, detail="Invalid video tracking mode.")
    content = await _read_upload_bounded(file)
    storage = LocalMediaStorage()
    obs, asset = create_canonical_observation(
        session=session,
        payload=CanonicalObservationInput(
            original_source_file=file.filename or "wildlife.mp4",
            data_source="video_upload",
            latitude=latitude,
            longitude=longitude,
            habitat=habitat,
            modality="video",
        ),
        media_bytes=content,
        media_filename=file.filename or "wildlife.mp4",
        media_type="video",
        storage=storage,
    )
    assert asset is not None
    vpath = storage.resolve_path(asset.storage_key)
    try:
        video_res = process_wildlife_video(vpath, mode=mode, sample_stride=sample_stride)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    for tr in video_res["tracks"]:
        session.add(
            Prediction(
                observation_id=obs.id,
                model_name="video_tracker+vision",
                decision_category=tr["decision_category"],
                candidate_species=tr["species_decision"] if tr["decision_category"] == "known_species" else None,
                scientific_name=tr["scientific_name"],
                confidence_score=tr["confidence_score"],
                start_time_sec=tr["first_timestamp_sec"],
                end_time_sec=tr["last_timestamp_sec"],
                requires_human_review=tr["decision_category"] != "known_species",
                explanation={"track_id": tr["track_id"], "behaviour_timeline": tr["behaviour_timeline"]},
            )
        )
    session.commit()
    return {"observation_id": obs.id, "modality": "video", **video_res}
