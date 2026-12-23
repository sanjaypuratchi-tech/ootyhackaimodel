"""Hardware-aware sensor registration, telemetry ingestion, and CSV import routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.database import get_db
from beyond_the_canopy.db.models import SensorDevice, SensorReading
from beyond_the_canopy.sensors.framework import (
    SUPPORTED_SENSOR_TYPES,
    SensorDeviceCreate,
    SensorEvent,
    import_sensor_csv,
    ingest_sensor_event,
    register_sensor_device,
)

router = APIRouter(prefix="/api/sensors", tags=["sensors"])


@router.get("/types")
def get_sensor_types() -> dict[str, Any]:
    return SUPPORTED_SENSOR_TYPES


@router.get("/devices")
def list_sensor_devices(session: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = session.execute(select(SensorDevice).order_by(SensorDevice.created_at.desc())).scalars().all()
    return [
        {
            "id": d.id,
            "sensor_id": d.sensor_id,
            "sensor_type": d.sensor_type,
            "device_manufacturer": d.device_manufacturer,
            "device_model": d.device_model,
            "adapter_name": d.adapter_name,
            "connection_mode": d.connection_mode,
            "is_physically_connected": d.is_physically_connected,
            "sample_rate_hz": d.sample_rate_hz,
            "min_frequency_hz": d.min_frequency_hz,
            "max_frequency_hz": d.max_frequency_hz,
            "latitude": d.latitude,
            "longitude": d.longitude,
            "calibration_metadata": d.calibration_metadata,
            "status": d.status,
        }
        for d in rows
    ]


@router.post("/devices")
def create_sensor_device(payload: SensorDeviceCreate, session: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        dev = register_sensor_device(session=session, payload=payload)
        session.commit()
        return {
            "id": dev.id,
            "sensor_id": dev.sensor_id,
            "sensor_type": dev.sensor_type,
            "adapter_name": dev.adapter_name,
            "is_physically_connected": dev.is_physically_connected,
            "status": dev.status,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/events")
def submit_sensor_event(event: SensorEvent, session: Session = Depends(get_db)) -> dict[str, Any]:
    reading, obs = ingest_sensor_event(session=session, event=event, create_observation=True)
    session.commit()
    return {
        "reading_id": reading.id,
        "observation_id": obs.id if obs else None,
        "sensor_id": reading.sensor_id,
        "sensor_type": reading.sensor_type,
        "measurement_type": reading.measurement_type,
        "measurement_value": reading.measurement_value,
        "unit": reading.unit,
        "decision_category": "sensor_only",
        "calibration_metadata": reading.calibration_metadata,
    }


@router.post("/import-csv")
async def upload_sensor_csv(
    file: UploadFile = File(...),
    is_sample_telemetry: bool = Form(default=False),
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    raw = await file.read()
    text = raw.decode("utf-8-sig", errors="replace")
    ingested = import_sensor_csv(
        session=session,
        csv_text=text,
        data_source=f"csv:{file.filename}",
        is_sample_telemetry=is_sample_telemetry,
    )
    session.commit()
    return {"imported_count": len(ingested), "readings": ingested}


@router.get("/readings")
def list_sensor_readings(limit: int = 100, session: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = session.execute(
        select(SensorReading).order_by(SensorReading.timestamp.desc()).limit(min(limit, 500))
    ).scalars().all()
    return [
        {
            "id": r.id,
            "sensor_id": r.sensor_id,
            "sensor_type": r.sensor_type,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            "latitude": r.latitude,
            "longitude": r.longitude,
            "measurement_type": r.measurement_type,
            "measurement_value": r.measurement_value,
            "unit": r.unit,
            "sample_rate": r.sample_rate,
            "calibration_metadata": r.calibration_metadata,
            "quality_status": r.quality_status,
            "is_sample_telemetry": r.is_sample_telemetry,
        }
        for r in rows
    ]
