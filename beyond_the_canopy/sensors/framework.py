"""Hardware-aware sensor adapters, standard SensorEvent schema, and telemetry ingestion.

Distinguishes passive wildlife microphones, ultrasonic detectors (preserving sample rate),
environmental/GPS sensors, thermal/night-vision cameras, and active sonar/ranging devices
(treated strictly as distance/echo telemetry, never as animal vocalizations).
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import DataProvenance, Observation, Prediction, SensorDevice, SensorReading


SUPPORTED_SENSOR_TYPES: dict[str, dict[str, Any]] = {
    "standard_microphone": {
        "label": "Standard Wildlife Microphone",
        "adapter": "passive_audio_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": 48000,
        "notes": "Passive audible-spectrum bioacoustic recording (20 Hz - 24 kHz).",
    },
    "microphone_array": {
        "label": "Multi-Channel Microphone Array",
        "adapter": "array_audio_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": 48000,
        "notes": "Supports direction-of-arrival and multi-channel synchronization.",
    },
    "ultrasonic_microphone": {
        "label": "Passive Ultrasonic Microphone / Bat Detector",
        "adapter": "ultrasonic_audio_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": 256000,
        "notes": "Preserves native high sample rate without downsampling ultrasonic frequencies (>20 kHz).",
    },
    "environmental_sensor": {
        "label": "Environmental / Weather Sensor",
        "adapter": "environmental_telemetry_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Temperature, humidity, barometric pressure, rainfall, air quality, light.",
    },
    "gps_receiver": {
        "label": "GPS / GNSS Receiver",
        "adapter": "gps_telemetry_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Coordinate and elevation telemetry.",
    },
    "thermal_camera": {
        "label": "Radiometric Thermal Camera",
        "adapter": "thermal_vision_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Requires real thermal hardware; standard RGB webcams cannot produce thermal data.",
    },
    "night_vision_camera": {
        "label": "Near-Infrared / Night-Vision Camera",
        "adapter": "nir_vision_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Near-infrared imaging, kept distinct from RGB and thermal datasets.",
    },
    "camera_trap": {
        "label": "Wildlife Camera Trap",
        "adapter": "camera_trap_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Motion-triggered wildlife photography sequences.",
    },
    "active_sonar_ranging": {
        "label": "Active Sonar / Ranging Sensor",
        "adapter": "ranging_telemetry_adapter",
        "passive_monitoring": False,
        "typical_sample_rate_hz": None,
        "notes": "Active pulse-echo distance telemetry ONLY; never treated as animal vocalization or default wildlife monitoring.",
    },
    "generic_environmental": {
        "label": "Future / Custom Environmental Hardware",
        "adapter": "generic_telemetry_adapter",
        "passive_monitoring": True,
        "typical_sample_rate_hz": None,
        "notes": "Extensible adapter for custom CSV/JSON/HTTP/MQTT/Serial telemetry.",
    },
}


class SensorDeviceCreate(BaseModel):
    sensor_id: str
    sensor_type: str
    device_manufacturer: str | None = None
    device_model: str | None = None
    adapter_name: str | None = None
    connection_mode: str = "offline_file"
    is_physically_connected: bool = False  # Never claim connected unless actually attached
    sample_rate_hz: int | None = None
    min_frequency_hz: float | None = None
    max_frequency_hz: float | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    calibration_metadata: dict[str, Any] = Field(default_factory=dict)


class SensorEvent(BaseModel):
    sensor_id: str
    sensor_type: str = "environmental_sensor"
    device_manufacturer: str | None = None
    device_model: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    measurement_type: str
    measurement_value: float
    unit: str
    sample_rate: int | None = None
    calibration_metadata: dict[str, Any] = Field(default_factory=dict)
    data_source: str = "sensor_telemetry"
    quality_status: str = "ok"
    is_sample_telemetry: bool = False


def register_sensor_device(session: Session, payload: SensorDeviceCreate) -> SensorDevice:
    if payload.sensor_type not in SUPPORTED_SENSOR_TYPES:
        raise ValueError(
            f"Unsupported sensor_type '{payload.sensor_type}'. "
            f"Supported: {sorted(SUPPORTED_SENSOR_TYPES.keys())}"
        )

    spec = SUPPORTED_SENSOR_TYPES[payload.sensor_type]
    existing = session.execute(
        select(SensorDevice).where(SensorDevice.sensor_id == payload.sensor_id)
    ).scalar_one_or_none()

    if existing:
        existing.sensor_type = payload.sensor_type
        existing.device_manufacturer = payload.device_manufacturer
        existing.device_model = payload.device_model
        existing.adapter_name = payload.adapter_name or spec["adapter"]
        existing.connection_mode = payload.connection_mode
        existing.is_physically_connected = payload.is_physically_connected
        existing.sample_rate_hz = payload.sample_rate_hz
        existing.min_frequency_hz = payload.min_frequency_hz
        existing.max_frequency_hz = payload.max_frequency_hz
        existing.latitude = payload.latitude
        existing.longitude = payload.longitude
        existing.calibration_metadata = payload.calibration_metadata
        session.flush()
        return existing

    device = SensorDevice(
        sensor_id=payload.sensor_id,
        sensor_type=payload.sensor_type,
        device_manufacturer=payload.device_manufacturer,
        device_model=payload.device_model,
        adapter_name=payload.adapter_name or spec["adapter"],
        connection_mode=payload.connection_mode,
        is_physically_connected=payload.is_physically_connected,
        sample_rate_hz=payload.sample_rate_hz,
        min_frequency_hz=payload.min_frequency_hz,
        max_frequency_hz=payload.max_frequency_hz,
        latitude=payload.latitude,
        longitude=payload.longitude,
        calibration_metadata=payload.calibration_metadata,
        status="connected" if payload.is_physically_connected else "registered_offline",
    )
    session.add(device)
    session.flush()
    return device


def ingest_sensor_event(
    session: Session,
    event: SensorEvent,
    create_observation: bool = True,
) -> tuple[SensorReading, Observation | None]:
    """Ingest a sensor event as telemetry — never misclassified as an animal species."""
    device = session.execute(
        select(SensorDevice).where(SensorDevice.sensor_id == event.sensor_id)
    ).scalar_one_or_none()
    if device is None:
        st = event.sensor_type if event.sensor_type in SUPPORTED_SENSOR_TYPES else "generic_environmental"
        device = register_sensor_device(
            session,
            SensorDeviceCreate(
                sensor_id=event.sensor_id,
                sensor_type=st,
                device_manufacturer=event.device_manufacturer,
                device_model=event.device_model,
                sample_rate_hz=event.sample_rate,
                latitude=event.latitude,
                longitude=event.longitude,
                calibration_metadata=event.calibration_metadata,
                is_physically_connected=False,
            ),
        )

    obs: Observation | None = None
    if create_observation:
        obs = Observation(
            sensor_device_id=device.id,
            data_source=event.data_source,
            observed_at=event.timestamp,
            latitude=event.latitude if event.latitude is not None else device.latitude,
            longitude=event.longitude if event.longitude is not None else device.longitude,
            modality="sensor",
            data_quality={"quality_status": event.quality_status},
            uncertainty_info={
                "status": "sensor_only_telemetry",
                "note": "Sensor telemetry recorded as environmental/hardware evidence, not a species classification.",
            },
            extra_metadata={
                "sensor_id": event.sensor_id,
                "sensor_type": event.sensor_type,
                "measurement_type": event.measurement_type,
                "measurement_value": event.measurement_value,
                "unit": event.unit,
                "calibration_metadata": event.calibration_metadata,
            },
            is_demo_data=event.is_sample_telemetry,
        )
        session.add(obs)
        session.flush()

        session.add(
            Prediction(
                observation_id=obs.id,
                model_name="sensor_telemetry_adapter",
                decision_category="sensor_only",
                candidate_species=None,
                scientific_name=None,
                confidence_score=0.0,
                quality_score=1.0 if event.quality_status == "ok" else 0.5,
                requires_human_review=False,
                explanation={
                    "summary": f"Recorded {event.measurement_type}={event.measurement_value} {event.unit} from {event.sensor_id}.",
                    "classification_policy": "Sensor-only telemetry is never classified as an animal species.",
                },
            )
        )
        session.add(
            DataProvenance(
                entity_type="observation",
                entity_id=obs.id,
                source_name=event.data_source,
                transformations=["sensor_event_ingestion"],
            )
        )

    reading = SensorReading(
        observation_id=obs.id if obs else None,
        sensor_device_id=device.id,
        sensor_id=event.sensor_id,
        sensor_type=event.sensor_type,
        timestamp=event.timestamp,
        latitude=event.latitude if event.latitude is not None else device.latitude,
        longitude=event.longitude if event.longitude is not None else device.longitude,
        measurement_type=event.measurement_type,
        measurement_value=event.measurement_value,
        unit=event.unit,
        sample_rate=event.sample_rate,
        calibration_metadata=event.calibration_metadata,
        data_source=event.data_source,
        quality_status=event.quality_status,
        is_sample_telemetry=event.is_sample_telemetry,
    )
    session.add(reading)
    session.flush()
    return reading, obs


def import_sensor_csv(
    session: Session,
    csv_text: str,
    data_source: str = "sensor_csv_import",
    is_sample_telemetry: bool = False,
) -> list[dict[str, Any]]:
    """Parse and ingest a sensor CSV log into sensor_devices, sensor_readings, and sensor-only observations."""
    reader = csv.DictReader(io.StringIO(csv_text))
    ingested: list[dict[str, Any]] = []
    for row in reader:
        sensor_id = (row.get("sensor_id") or row.get("device_id") or "unknown_sensor").strip()
        sensor_type = (row.get("sensor_type") or "environmental_sensor").strip()
        ts_raw = (row.get("timestamp") or row.get("datetime") or "").strip()
        try:
            ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")) if ts_raw else datetime.now(timezone.utc)
        except ValueError:
            ts = datetime.now(timezone.utc)

        cal_raw = row.get("calibration_metadata") or row.get("calibration") or ""
        cal_meta: dict[str, Any] = {}
        if cal_raw:
            try:
                cal_meta = json.loads(cal_raw)
            except json.JSONDecodeError:
                cal_meta = {"raw": cal_raw}

        def _opt_float(key: str) -> float | None:
            v = row.get(key)
            if v is None or str(v).strip() == "":
                return None
            return float(v)

        def _opt_int(key: str) -> int | None:
            v = row.get(key)
            if v is None or str(v).strip() == "":
                return None
            return int(float(v))

        event = SensorEvent(
            sensor_id=sensor_id,
            sensor_type=sensor_type,
            device_manufacturer=(row.get("device_manufacturer") or "").strip() or None,
            device_model=(row.get("device_model") or "").strip() or None,
            timestamp=ts,
            latitude=_opt_float("latitude"),
            longitude=_opt_float("longitude"),
            measurement_type=(row.get("measurement_type") or "value").strip(),
            measurement_value=float(row.get("measurement_value") or 0.0),
            unit=(row.get("unit") or "unit").strip(),
            sample_rate=_opt_int("sample_rate"),
            calibration_metadata=cal_meta,
            data_source=data_source,
            quality_status=(row.get("quality_status") or "ok").strip(),
            is_sample_telemetry=is_sample_telemetry,
        )
        reading, obs = ingest_sensor_event(session, event, create_observation=True)
        ingested.append(
            {
                "reading_id": reading.id,
                "observation_id": obs.id if obs else None,
                "sensor_id": reading.sensor_id,
                "measurement_type": reading.measurement_type,
                "measurement_value": reading.measurement_value,
                "unit": reading.unit,
            }
        )
    return ingested
