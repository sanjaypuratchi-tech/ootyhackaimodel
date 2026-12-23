"""Environment-based configuration for Beyond the Canopy.

Secrets such as ADAPTION_API_KEY are loaded only from environment / .env
and are never exposed in public config dumps or frontend responses.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load private .env if present (never overrides explicit environment variables)
load_dotenv(override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Beyond the Canopy", alias="BTC_APP_NAME")
    host: str = Field(default="127.0.0.1", alias="BTC_HOST")
    port: int = Field(default=8000, alias="BTC_PORT")
    debug: bool = Field(default=False, alias="BTC_DEBUG")
    offline_mode: bool = Field(default=False, alias="BTC_OFFLINE_MODE")

    data_dir: Path = Field(default=Path("./data"), alias="BTC_DATA_DIR")
    storage_dir: Path = Field(default=Path("./storage"), alias="BTC_STORAGE_DIR")
    backup_dir: Path = Field(default=Path("./backups"), alias="BTC_BACKUP_DIR")
    model_cache_dir: Path = Field(default=Path("./models_cache"), alias="BTC_MODEL_CACHE_DIR")
    database_url: str = Field(
        default="sqlite:///./data/beyond_the_canopy.db", alias="BTC_DATABASE_URL"
    )
    max_upload_mb: int = Field(default=100, alias="BTC_MAX_UPLOAD_MB")

    # Model settings
    device: str = Field(default="auto", alias="BTC_DEVICE")
    birdnet_min_confidence: float = Field(default=0.25, alias="BTC_BIRDNET_MIN_CONFIDENCE")
    unknown_novelty_threshold: float = Field(default=0.55, alias="BTC_UNKNOWN_NOVELTY_THRESHOLD")
    fusion_time_tolerance_sec: int = Field(default=300, alias="BTC_FUSION_TIME_TOLERANCE_SEC")
    fusion_distance_tolerance_m: float = Field(
        default=500.0, alias="BTC_FUSION_DISTANCE_TOLERANCE_M"
    )

    # External connectors
    enable_gbif: bool = Field(default=True, alias="BTC_ENABLE_GBIF")
    enable_inaturalist: bool = Field(default=True, alias="BTC_ENABLE_INATURALIST")
    enable_xenocanto: bool = Field(default=True, alias="BTC_ENABLE_XENOCANTO")
    enable_ebird: bool = Field(default=False, alias="BTC_ENABLE_EBIRD")
    ebird_api_key: str = Field(default="", alias="EBIRD_API_KEY")
    xenocanto_api_key: str = Field(default="", alias="XENOCANTO_API_KEY")

    # Adaption Labs (secret read strictly from backend env)
    adaption_api_key: str = Field(default="", alias="ADAPTION_API_KEY")
    adaption_require_upload_approval: bool = Field(
        default=True, alias="BTC_ADAPTION_REQUIRE_UPLOAD_APPROVAL"
    )

    def ensure_directories(self) -> None:
        for directory in (self.data_dir, self.storage_dir, self.backup_dir, self.model_cache_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def safe_public_dict(self) -> dict[str, Any]:
        """Return non-secret settings safe to display in UI / diagnostics."""
        return {
            "app_name": self.app_name,
            "offline_mode": self.offline_mode,
            "device": self.device,
            "max_upload_mb": self.max_upload_mb,
            "birdnet_min_confidence": self.birdnet_min_confidence,
            "unknown_novelty_threshold": self.unknown_novelty_threshold,
            "fusion_time_tolerance_sec": self.fusion_time_tolerance_sec,
            "fusion_distance_tolerance_m": self.fusion_distance_tolerance_m,
            "connectors": {
                "gbif": self.enable_gbif,
                "inaturalist": self.enable_inaturalist,
                "xenocanto": self.enable_xenocanto,
                "ebird": self.enable_ebird and bool(self.ebird_api_key),
            },
            "adaption_configured": bool(self.adaption_api_key or os.getenv("ADAPTION_API_KEY")),
            "adaption_require_upload_approval": self.adaption_require_upload_approval,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
