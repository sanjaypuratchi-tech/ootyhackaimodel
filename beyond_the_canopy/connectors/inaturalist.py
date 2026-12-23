"""iNaturalist wildlife observations connector."""

from __future__ import annotations

from sqlalchemy.orm import Session

from beyond_the_canopy.connectors.base import BaseBiodiversityConnector
from beyond_the_canopy.db.models import ExternalSourceRecord


class INaturalistConnector(BaseBiodiversityConnector):
    provider_name = "inaturalist"
    min_interval_sec = 0.6

    def _fetch_live(self, session: Session, query: str, limit: int = 10) -> list[ExternalSourceRecord]:
        data = self._get_json(
            "https://api.inaturalist.org/v1/observations",
            params={"q": query, "per_page": min(limit, 25)},
        )
        saved: list[ExternalSourceRecord] = []
        for item in data.get("results", []):
            oid = str(item.get("id") or "")
            if not oid:
                continue
            taxon = item.get("taxon") or {}
            geojson = item.get("geojson") or {}
            coords = geojson.get("coordinates") or [None, None]
            lon, lat = (coords[0], coords[1]) if len(coords) >= 2 else (None, None)
            user = item.get("user") or {}
            saved.append(
                self.upsert_record(
                    session=session,
                    external_id=oid,
                    scientific_name=taxon.get("name"),
                    common_name=taxon.get("preferred_common_name"),
                    latitude=lat,
                    longitude=lon,
                    licence=item.get("license_code"),
                    attribution=user.get("name") or user.get("login") or "iNaturalist Observer",
                    source_url=item.get("uri") or f"https://www.inaturalist.org/observations/{oid}",
                    is_scientifically_verified=item.get("quality_grade") == "research",
                    payload={"quality_grade": item.get("quality_grade"), "place_guess": item.get("place_guess")},
                )
            )
        return saved
