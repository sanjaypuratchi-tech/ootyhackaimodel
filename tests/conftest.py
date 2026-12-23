"""Pytest fixtures providing isolated temporary DB, storage, backups, and FastAPI TestClient."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db import database as db_mod
from beyond_the_canopy.services.connectivity import get_connectivity_manager


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    storage_dir = tmp_path / "storage"
    backup_dir = tmp_path / "backups"
    model_cache = tmp_path / "models_cache"
    db_file = data_dir / "test_btc.db"

    monkeypatch.setenv("BTC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("BTC_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("BTC_BACKUP_DIR", str(backup_dir))
    monkeypatch.setenv("BTC_MODEL_CACHE_DIR", str(model_cache))
    monkeypatch.setenv("BTC_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("ADAPTION_API_KEY", "")
    monkeypatch.setenv("BTC_OFFLINE_MODE", "false")
    monkeypatch.setenv("BTC_LIGHTWEIGHT_MODE", "1")

    get_settings.cache_clear()
    get_connectivity_manager.cache_clear()
    db_mod._engine = None
    db_mod._SessionLocal = None
    db_mod.init_db()

    yield tmp_path

    if db_mod._engine is not None:
        db_mod._engine.dispose()
    db_mod._engine = None
    db_mod._SessionLocal = None
    get_settings.cache_clear()
    get_connectivity_manager.cache_clear()


@pytest.fixture()
def client(test_env: Path) -> TestClient:
    from beyond_the_canopy.api.app import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc


def make_rgb_png_bytes(width: int = 128, height: int = 128, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 120, size=(height, width, 3), dtype=np.uint8)
    # Add a clear high-contrast foreground object in the center
    arr[40:88, 40:88, 0] = 220
    arr[40:88, 40:88, 1] = 180
    arr[40:88, 40:88, 2] = 60
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_radiometric_thermal_tiff_bytes(width: int = 96, height: int = 96) -> bytes:
    # 16-bit centi-Kelvin radiometric array (~293.15 K = 20 C background, ~310.15 K = 37 C warm animal hotspot)
    arr = np.full((height, width), 29315, dtype=np.uint16)
    arr[32:56, 36:60] = 31015
    img = Image.fromarray(arr, mode="I;16")
    buf = io.BytesIO()
    img.save(buf, format="TIFF")
    return buf.getvalue()


def make_wav_bytes(
    freq_hz: float = 2800.0,
    duration_sec: float = 2.0,
    sample_rate: int = 32000,
    amplitude: float = 0.6,
) -> bytes:
    n_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", max(-32768, min(32767, val))))
        wf.writeframes(bytes(frames))
    return buf.getvalue()
