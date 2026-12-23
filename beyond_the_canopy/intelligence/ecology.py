"""Ecological intelligence, habitat analysis, coordinate privacy, and cautious risk monitoring.

Never invents environmental dangers from missing data. Every risk event cites
underlying evidence records, date, source, and confidence.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import (
    EcologicalRiskEvent,
    Observation,
    SensorDevice,
    SensorReading,
    Species,
    UnknownObservation,
)


def mask_sensitive_coordinates(
    latitude: float | None,
    longitude: float | None,
    is_sensitive: bool,
    public_view: bool = True,
) -> tuple[float | None, float | None, bool]:
    """Restrict exact coordinates for sensitive/endangered species in public views (~11 km grid)."""
    if latitude is None or longitude is None:
        return None, None, False
    if is_sensitive and public_view:
        return round(latitude, 1), round(longitude, 1), True
    return latitude, longitude, False


def build_ecological_map_data(session: Session, public_view: bool = True) -> dict[str, Any]:
    """Build interactive map payload with observations, unknown clusters, sensors, habitats, and risks."""
    sensitive_species = {
        s.scientific_name
        for s in session.execute(select(Species).where(Species.is_sensitive.is_(True))).scalars().all()
    }
    unknown_by_obs = {
        u.observation_id: u for u in session.execute(select(UnknownObservation)).scalars().all()
    }

    observations = session.execute(select(Observation)).scalars().all()
    markers: list[dict[str, Any]] = []
    habitat_counts: Counter[str] = Counter()

    for obs in observations:
        if obs.habitat:
            habitat_counts[obs.habitat] += 1
        if obs.latitude is None or obs.longitude is None:
            continue
        is_sens = bool(obs.scientific_name and obs.scientific_name in sensitive_species)
        lat, lon, masked = mask_sensitive_coordinates(obs.latitude, obs.longitude, is_sens, public_view)
        unk = unknown_by_obs.get(obs.id)
        markers.append(
            {
                "observation_id": obs.id,
                "modality": obs.modality,
                "species_label": obs.species_label,
                "scientific_name": obs.scientific_name,
                "habitat": obs.habitat,
                "latitude": lat,
                "longitude": lon,
                "coordinates_masked": masked,
                "observed_at": obs.observed_at.isoformat() if obs.observed_at else None,
                "is_unknown": unk is not None,
                "novelty_score": unk.novelty_score if unk else None,
                "cluster_id": unk.cluster_id if unk else None,
                "is_demo_data": obs.is_demo_data,
            }
        )

    sensors = session.execute(select(SensorDevice)).scalars().all()
    sensor_markers = [
        {
            "sensor_id": s.sensor_id,
            "sensor_type": s.sensor_type,
            "latitude": s.latitude,
            "longitude": s.longitude,
            "is_physically_connected": s.is_physically_connected,
            "status": s.status,
        }
        for s in sensors
        if s.latitude is not None and s.longitude is not None
    ]

    risks = session.execute(select(EcologicalRiskEvent)).scalars().all()
    risk_markers = [
        {
            "id": r.id,
            "event_type": r.event_type,
            "severity": r.severity,
            "latitude": r.latitude,
            "longitude": r.longitude,
            "habitat": r.habitat,
            "confidence": r.confidence,
            "evidence_summary": r.evidence_summary,
            "evidence_records": r.evidence_records,
            "source": r.source,
            "detected_at": r.detected_at.isoformat() if r.detected_at else None,
        }
        for r in risks
    ]

    return {
        "observation_markers": markers,
        "sensor_locations": sensor_markers,
        "risk_events": risk_markers,
        "habitat_distribution": dict(habitat_counts),
        "public_view_coordinate_masking": public_view,
    }


def analyze_ecological_risks(session: Session) -> list[dict[str, Any]]:
    """Scientifically cautious environmental risk detection from real sensor anomalies and repeated unusual events.

    Never fabricates risks when data is missing.
    """
    detected: list[dict[str, Any]] = []
    readings = session.execute(select(SensorReading)).scalars().all()

    # Group sensor readings by (sensor_id, measurement_type) and flag >2.5 sigma anomalies (need >=5 points)
    grouped: dict[tuple[str, str], list[SensorReading]] = {}
    for r in readings:
        grouped.setdefault((r.sensor_id, r.measurement_type), []).append(r)

    for (sensor_id, mtype), items in grouped.items():
        if len(items) < 5:
            continue
        vals = np.array([i.measurement_value for i in items], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std())
        if std < 1e-6:
            continue
        for item in items:
            z = abs(item.measurement_value - mean) / std
            if z >= 2.5:
                severity = "high" if z >= 3.5 else "medium"
                conf = round(min(0.95, 0.5 + 0.12 * z), 3)
                event = EcologicalRiskEvent(
                    event_type="environmental_sensor_anomaly",
                    severity=severity,
                    latitude=item.latitude,
                    longitude=item.longitude,
                    confidence=conf,
                    evidence_summary=(
                        f"Sensor '{sensor_id}' recorded {mtype}={item.measurement_value} {item.unit} "
                        f"(z={z:.2f} vs station baseline mean={mean:.2f}, n={len(items)})."
                    ),
                    evidence_records=[
                        {
                            "sensor_reading_id": item.id,
                            "sensor_id": sensor_id,
                            "measurement_type": mtype,
                            "value": item.measurement_value,
                            "unit": item.unit,
                            "z_score": round(z, 2),
                            "timestamp": item.timestamp.isoformat(),
                        }
                    ],
                    source=f"sensor:{sensor_id}",
                    detected_at=datetime.now(timezone.utc),
                )
                session.add(event)
                session.flush()
                detected.append(
                    {
                        "id": event.id,
                        "event_type": event.event_type,
                        "severity": event.severity,
                        "confidence": event.confidence,
                        "evidence_summary": event.evidence_summary,
                        "source": event.source,
                    }
                )

    return detected
