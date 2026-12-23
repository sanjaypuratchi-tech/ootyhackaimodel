"""Lazy-loading ModelRegistry with health checks, fallback reporting, and DB sync."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import ModelRegistryRecord
from beyond_the_canopy.models.base import BaseModelAdapter
from beyond_the_canopy.models.birdnet_adapter import BirdNETAdapter
from beyond_the_canopy.models.opensoundscape_adapter import OpenSoundscapeAdapter
from beyond_the_canopy.models.perch_adapter import PerchHopliteAdapter
from beyond_the_canopy.models.thermal_adapter import ThermalVisionAdapter
from beyond_the_canopy.models.vision_adapter import VisionRecognitionAdapter


class ModelRegistry:
    """Manages independent, lazy-loaded model adapters across modalities."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseModelAdapter] = {
            "birdnet_analyzer": BirdNETAdapter(),
            "perch_hoplite": PerchHopliteAdapter(),
            "opensoundscape": OpenSoundscapeAdapter(),
            "wildlife_vision_adapter": VisionRecognitionAdapter(),
            "thermal_vision_adapter": ThermalVisionAdapter(),
        }

    def get(self, name: str) -> BaseModelAdapter:
        if name not in self._adapters:
            raise KeyError(f"Unknown model adapter: {name}")
        return self._adapters[name]

    def list_adapters(self) -> list[str]:
        return list(self._adapters.keys())

    def get_by_modality(self, modality: str) -> list[BaseModelAdapter]:
        return [a for a in self._adapters.values() if modality in a.get_supported_modalities()]

    def health_report(self, session: Session | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        now = datetime.now(timezone.utc)
        for name, adapter in self._adapters.items():
            try:
                hc = adapter.health_check()
                info = adapter.get_model_information()
                results.append(hc)
                if session is not None:
                    rec = session.execute(
                        select(ModelRegistryRecord).where(ModelRegistryRecord.model_name == info.model_name)
                    ).scalar_one_or_none()
                    if rec is None:
                        rec = ModelRegistryRecord(
                            model_name=info.model_name,
                            version=info.version,
                            modality=info.modality,
                        )
                        session.add(rec)
                    rec.version = info.version
                    rec.modality = info.modality
                    rec.supported_formats = info.supported_formats
                    rec.class_coverage = info.class_coverage
                    rec.execution_device = info.execution_device
                    rec.is_available = info.is_available
                    rec.is_fallback = info.is_fallback
                    rec.last_health_check = now
                    rec.last_error = info.last_error
            except Exception as exc:
                results.append({"healthy": False, "model_name": name, "error": str(exc)})
        if session is not None:
            session.flush()
        return results


@lru_cache(maxsize=1)
def get_model_registry() -> ModelRegistry:
    return ModelRegistry()
