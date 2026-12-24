"""eBird regional observations and taxonomy connector (requires EBIRD_API_KEY)."""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.connectors.base import BaseBiodiversityConnector
from beyond_the_canopy.db.models import ExternalSourceRecord


class EBirdConnector(BaseBiodiversityConnector):
    provider_name = "ebird"
    min_interval_sec = 0.6

    def _fetch_live(self, session: Session, query: str, limit: int = 10) -> list[ExternalSourceRecord]:
        settings = get_settings()
        if not settings.ebird_api_key:
            raise RuntimeError("EBIRD_API_KEY is not configured in backend environment.")
        raw_code = query.strip().upper()
        region_code = raw_code if re.fullmatch(r"[A-Z0-9-]{2,8}", raw_code) else "US"
        data = self._get_json(
            f"https://api.ebird.org/v2/data/obs/{region_code}/recent",
            params={"maxResults": min(limit, 25)},
            headers={"X-eBirdApiToken": settings.ebird_api_key},
        )
        saved: list[ExternalSourceRecord] = []
        items = data if isinstance(data, list) else []
        for item in items[:limit]:
            sub_id = str(item.get("subId") or "")
            sp_code = str(item.get("speciesCode") or "")
            ext_id = f"{sub_id}_{sp_code}"
            saved.append(
                self.upsert_record(
                    session=session,
                    external_id=ext_id,
                    scientific_name=item.get("sciName"),
                    common_name=item.get("comName"),
                    latitude=item.get("lat"),
                    longitude=item.get("lng"),
                    licence="eBird Terms of Use",
                    attribution="Cornell Lab of Ornithology / eBird",
                    source_url=f"https://ebird.org/checklist/{sub_id}" if sub_id else "https://ebird.org/",
                    is_scientifically_verified=bool(item.get("obsReviewed", False)),
                    payload={"locName": item.get("locName"), "obsDt": item.get("obsDt")},
                )
            )
        return saved
