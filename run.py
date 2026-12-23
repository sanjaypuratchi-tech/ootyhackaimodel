"""Launch Beyond the Canopy local server."""

from __future__ import annotations

import uvicorn

from beyond_the_canopy.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "beyond_the_canopy.api.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    main()
