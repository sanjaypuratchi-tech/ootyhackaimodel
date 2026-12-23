"""GBIF taxonomy and occurrence connector."""

from __future__ import annotations

from sqlalchemy.orm import Session

from beyond_the_canopy.connectors.base import BaseBiodiversityConnector
from beyond_the_canopy.db.models import ExternalSourceRecord


class GBIFConnector(BaseBiodiversityConnector):
    provider_name = "gbif"
    min_interval_sec = 0.4

    def _fetch_live(self, session: Session, query: str, limit: int = 10) -> list[ExternalSourceRecord]:
        data = self._get_json(
            "https://api.gbif.org/v1/occurrence/search",
            params={"q": query, "limit": min(limit, 25)},
        )
        saved: list[ExternalSourceRecord] = []
        for item in data.get("results", []):
            key = str(item.get("key") or item.get("gbifID") or "")
            if not key:
                continue
            saved.append(
                self.upsert_record(
                    session=session,
                    external_id=key,
                    scientific_name=item.get("scientificName") or item.get("species"),
                    common_name=item.get("vernacularName"),
                    latitude=item.get("decimalLatitude"),
                    longitude=item.get("decimalLongitude"),
                    licence=item.get("license"),
                    attribution=item.get("rightsHolder") or item.get("institutionCode") or "GBIF Contributor",
                    source_url=f"https://www.gbif.org/occurrence/{key}",
                    is_scientifically_verified=item.get("basisOfRecord") == "PRESERVED_SPECIMEN",
                    payload={"datasetKey": item.get("datasetKey"), "country": item.get("country")},
                )
            )
        return saved
