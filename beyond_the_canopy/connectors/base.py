"""Base connector with rate limiting, offline caching, provenance, and attribution preservation."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import DataProvenance, ExternalSourceRecord
from beyond_the_canopy.logging_config import get_logger
from beyond_the_canopy.services.connectivity import get_connectivity_manager

logger = get_logger("connectors")


class BaseBiodiversityConnector(ABC):
    provider_name: str = "base"
    min_interval_sec: float = 0.5

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._last_call_ts: float = 0.0

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_call_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_ts = time.monotonic()

    def _get_json(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> dict[str, Any]:
        self._respect_rate_limit()
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def get_cached(self, session: Session, query: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        stmt = select(ExternalSourceRecord).where(ExternalSourceRecord.provider == self.provider_name)
        if query:
            like = f"%{query}%"
            stmt = stmt.where(
                ExternalSourceRecord.scientific_name.ilike(like)
                | ExternalSourceRecord.common_name.ilike(like)
            )
        rows = session.execute(stmt.limit(limit)).scalars().all()
        return [self._serialize(r) for r in rows]

    @staticmethod
    def _serialize(rec: ExternalSourceRecord) -> dict[str, Any]:
        return {
            "id": rec.id,
            "provider": rec.provider,
            "external_id": rec.external_id,
            "scientific_name": rec.scientific_name,
            "common_name": rec.common_name,
            "latitude": rec.latitude,
            "longitude": rec.longitude,
            "licence": rec.licence,
            "attribution": rec.attribution,
            "source_url": rec.source_url,
            "is_scientifically_verified": rec.is_scientifically_verified,
            "retrieved_at": rec.retrieved_at.isoformat() if rec.retrieved_at else None,
        }

    def upsert_record(
        self,
        session: Session,
        external_id: str,
        scientific_name: str | None,
        common_name: str | None,
        latitude: float | None,
        longitude: float | None,
        licence: str | None,
        attribution: str | None,
        source_url: str | None,
        is_scientifically_verified: bool,
        payload: dict[str, Any],
    ) -> ExternalSourceRecord:
        existing = session.execute(
            select(ExternalSourceRecord).where(
                ExternalSourceRecord.provider == self.provider_name,
                ExternalSourceRecord.external_id == str(external_id),
            )
        ).scalar_one_or_none()

        now = datetime.now(timezone.utc)
        if existing is not None:
            existing.retrieved_at = now
            existing.licence = licence or existing.licence
            existing.attribution = attribution or existing.attribution
            session.flush()
            return existing

        rec = ExternalSourceRecord(
            provider=self.provider_name,
            external_id=str(external_id),
            scientific_name=scientific_name,
            common_name=common_name,
            latitude=latitude,
            longitude=longitude,
            licence=licence,
            attribution=attribution,
            source_url=source_url,
            is_scientifically_verified=is_scientifically_verified,
            payload=payload,
            retrieved_at=now,
        )
        session.add(rec)
        session.flush()

        session.add(
            DataProvenance(
                entity_type="external_source",
                entity_id=rec.id,
                source_name=self.provider_name,
                original_uri=source_url,
                licence=licence,
                attribution=attribution,
                transformations=["external_api_cache"],
            )
        )
        session.flush()
        return rec

    def search(self, session: Session, query: str, limit: int = 10) -> dict[str, Any]:
        conn = get_connectivity_manager()
        if not self.enabled:
            return {
                "provider": self.provider_name,
                "status": "disabled",
                "cached_only": True,
                "records": self.get_cached(session, query=query, limit=limit),
                "note": "Connector is disabled; returning local cached records only.",
            }
        if conn.is_offline:
            return {
                "provider": self.provider_name,
                "status": "offline_cache",
                "cached_only": True,
                "records": self.get_cached(session, query=query, limit=limit),
                "note": "Application is in OFFLINE MODE; returning cached supporting evidence only.",
            }
        try:
            records = self._fetch_live(session=session, query=query, limit=limit)
            return {
                "provider": self.provider_name,
                "status": "live",
                "cached_only": False,
                "records": [self._serialize(r) for r in records],
                "scientific_notice": "External records are supporting evidence only and do not automatically confirm AI detections.",
            }
        except Exception as exc:
            from beyond_the_canopy.logging_config import redact_secrets

            safe_err = redact_secrets(str(exc))
            logger.warning("Connector %s live query failed: %s", self.provider_name, safe_err)
            return {
                "provider": self.provider_name,
                "status": "fallback_cache",
                "cached_only": True,
                "error": safe_err,
                "records": self.get_cached(session, query=query, limit=limit),
            }

    @abstractmethod
    def _fetch_live(self, session: Session, query: str, limit: int = 10) -> list[ExternalSourceRecord]:
        ...
