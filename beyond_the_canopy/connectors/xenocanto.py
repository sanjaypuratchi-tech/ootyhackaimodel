"""Xeno-canto wildlife bioacoustic recordings connector."""

from __future__ import annotations

from sqlalchemy.orm import Session

from beyond_the_canopy.connectors.base import BaseBiodiversityConnector
from beyond_the_canopy.db.models import ExternalSourceRecord


class XenoCantoConnector(BaseBiodiversityConnector):
    provider_name = "xenocanto"
    min_interval_sec = 0.7

    def _fetch_live(self, session: Session, query: str, limit: int = 10) -> list[ExternalSourceRecord]:
        data = self._get_json(
            "https://xeno-canto.org/api/2/recordings",
            params={"query": query},
        )
        saved: list[ExternalSourceRecord] = []
        for item in data.get("recordings", [])[:limit]:
            rec_id = str(item.get("id") or "")
            if not rec_id:
                continue
            lat = float(item["lat"]) if item.get("lat") else None
            lon = float(item["lng"]) if item.get("lng") else None
            sci = f"{item.get('gen', '')} {item.get('sp', '')}".strip() or None
            saved.append(
                self.upsert_record(
                    session=session,
                    external_id=rec_id,
                    scientific_name=sci,
                    common_name=item.get("en"),
                    latitude=lat,
                    longitude=lon,
                    licence=item.get("lic"),
                    attribution=item.get("rec") or "Xeno-canto Recordist",
                    source_url=f"https://xeno-canto.org/{rec_id}",
                    is_scientifically_verified=item.get("q") in ("A", "B"),
                    payload={"country": item.get("cnt"), "type": item.get("type"), "quality": item.get("q")},
                )
            )
        return saved
