"""Online/offline mode monitor and deduplicated pending synchronization queue."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import SyncQueueItem


class ConnectivityManager:
    """Manages explicit offline/online operational mode without blocking local inference."""

    def __init__(self) -> None:
        self._offline_mode: bool = get_settings().offline_mode

    @property
    def is_offline(self) -> bool:
        return self._offline_mode

    def set_offline_mode(self, offline: bool) -> dict[str, Any]:
        self._offline_mode = bool(offline)
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "mode": "OFFLINE" if self._offline_mode else "ONLINE",
            "offline_mode": self._offline_mode,
            "local_inference_available": True,
            "external_connectors_allowed": not self._offline_mode,
            "adaption_cloud_allowed": not self._offline_mode,
        }

    def enqueue_sync(
        self,
        session: Session,
        operation_type: str,
        target_provider: str,
        dedupe_key: str,
        payload: dict[str, Any],
    ) -> SyncQueueItem:
        existing = session.execute(
            select(SyncQueueItem).where(SyncQueueItem.dedupe_key == dedupe_key)
        ).scalar_one_or_none()
        if existing is not None:
            return existing
        item = SyncQueueItem(
            operation_type=operation_type,
            target_provider=target_provider,
            dedupe_key=dedupe_key,
            payload=payload,
            status="pending",
        )
        session.add(item)
        session.flush()
        return item

    def flush_sync_queue(self, session: Session) -> dict[str, Any]:
        if self._offline_mode:
            pending_count = len(
                session.execute(select(SyncQueueItem).where(SyncQueueItem.status == "pending")).scalars().all()
            )
            return {
                "flushed": 0,
                "pending": pending_count,
                "note": "Cannot flush sync queue while in OFFLINE MODE.",
            }

        pending = session.execute(
            select(SyncQueueItem).where(SyncQueueItem.status == "pending")
        ).scalars().all()
        synced = 0
        for item in pending:
            item.attempts += 1
            item.status = "synced"
            item.synced_at = datetime.now(timezone.utc)
            synced += 1
        session.flush()
        return {"flushed": synced, "pending": 0}


@lru_cache(maxsize=1)
def get_connectivity_manager() -> ConnectivityManager:
    return ConnectivityManager()
