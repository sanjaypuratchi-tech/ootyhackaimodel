"""Main FastAPI application entry point for Beyond the Canopy."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from beyond_the_canopy import __version__
from beyond_the_canopy.api.routes_ecology import router as ecology_router
from beyond_the_canopy.api.routes_ghost import router as ghost_router
from beyond_the_canopy.api.routes_observations import router as observations_router
from beyond_the_canopy.api.routes_research import router as research_router
from beyond_the_canopy.api.routes_sensors import router as sensors_router
from beyond_the_canopy.api.routes_system import router as system_router
from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.database import init_db
from beyond_the_canopy.logging_config import configure_logging

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    import os

    configure_logging()
    get_settings().ensure_directories()
    init_db()
    # Eagerly warm up cached vision + audio models on startup so first uploads are instant
    if os.getenv("BTC_LIGHTWEIGHT_MODE", "").lower() not in ("1", "true", "yes"):
        try:
            from beyond_the_canopy.models.registry import get_model_registry

            reg = get_model_registry()
            reg.get("wildlife_vision_adapter").ensure_loaded()
            reg.get("birdnet_analyzer").ensure_loaded()
        except Exception:
            pass
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Autonomous Multimodal Biodiversity Intelligence, Recognition and Discovery Platform",
        lifespan=lifespan,
    )
    allowed_origins = [
        f"http://{settings.host}:{settings.port}",
        f"http://127.0.0.1:{settings.port}",
        f"http://localhost:{settings.port}",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(set(allowed_origins)),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "Accept"],
    )

    app.include_router(observations_router)
    app.include_router(research_router)
    app.include_router(ecology_router)
    app.include_router(sensors_router)
    app.include_router(ghost_router)
    app.include_router(system_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if idx.exists():
            return FileResponse(idx)
        return {"name": settings.app_name, "version": __version__, "docs": "/docs"}

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
