"""Timestamped backup and restore module with SHA-256 integrity validation."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import BackupHistory


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_sqlite_db_path() -> Path | None:
    url = get_settings().database_url
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///") :]
        if raw and raw != ":memory:":
            return Path(raw).resolve()
    return None


def create_timestamped_backup(
    session: Session,
    backup_type: str = "manual",
    backup_dir: Path | None = None,
) -> BackupHistory:
    """Create a non-overwriting timestamped ZIP backup of DB, metadata manifest, and configs."""
    settings = get_settings()
    target_dir = (backup_dir or settings.backup_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    zip_path = target_dir / f"btc_backup_{backup_type}_{stamp}.zip"

    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backup_type": backup_type,
        "files": [],
        "config": settings.safe_public_dict(),
    }

    db_path = _resolve_sqlite_db_path()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if db_path and db_path.exists():
            # Use SQLite online backup API to a temp file for a clean consistent snapshot
            tmp_db = target_dir / f".tmp_snapshot_{stamp}.db"
            try:
                src = sqlite3.connect(str(db_path))
                dst = sqlite3.connect(str(tmp_db))
                with dst:
                    src.backup(dst)
                src.close()
                dst.close()
                db_hash = _sha256_file(tmp_db)
                zf.write(tmp_db, arcname="database/beyond_the_canopy.db")
                manifest["files"].append(
                    {"arcname": "database/beyond_the_canopy.db", "sha256": db_hash, "size": tmp_db.stat().st_size}
                )
            finally:
                if tmp_db.exists():
                    tmp_db.unlink()

        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    zip_hash = _sha256_file(zip_path)
    record = BackupHistory(
        backup_path=str(zip_path),
        backup_type=backup_type,
        sha256_checksum=zip_hash,
        size_bytes=zip_path.stat().st_size,
        manifest=manifest,
        integrity_verified=True,
    )
    session.add(record)
    session.flush()
    return record


def verify_and_restore_backup(
    backup_path: str | Path,
    restore_db_target: Path | None = None,
) -> dict[str, Any]:
    """Validate backup ZIP & SHA-256 checksums, then safely restore database snapshot."""
    bpath = Path(backup_path).resolve()
    if not bpath.exists():
        raise FileNotFoundError(f"Backup archive not found: {bpath}")

    with zipfile.ZipFile(bpath, "r") as zf:
        bad_file = zf.testzip()
        if bad_file is not None:
            raise ValueError(f"Corrupted file inside backup archive: {bad_file}")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        restored_db: str | None = None
        for entry in manifest.get("files", []):
            arcname = entry["arcname"]
            expected_hash = entry["sha256"]
            data = zf.read(arcname)
            actual_hash = hashlib.sha256(data).hexdigest()
            if actual_hash != expected_hash:
                raise ValueError(f"Checksum mismatch for {arcname}: expected {expected_hash}, got {actual_hash}")

            if arcname == "database/beyond_the_canopy.db" and restore_db_target is not None:
                restore_db_target.parent.mkdir(parents=True, exist_ok=True)
                if restore_db_target.exists():
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    shutil.copy2(restore_db_target, restore_db_target.with_name(f"{restore_db_target.stem}_pre_restore_{stamp}.db"))
                restore_db_target.write_bytes(data)
                # Validate SQLite integrity_check
                conn = sqlite3.connect(str(restore_db_target))
                check = conn.execute("PRAGMA integrity_check").fetchone()
                conn.close()
                if not check or check[0] != "ok":
                    raise ValueError(f"Restored SQLite failed integrity_check: {check}")
                restored_db = str(restore_db_target)

    return {
        "verified": True,
        "backup_path": str(bpath),
        "manifest_created_at": manifest.get("created_at"),
        "restored_db_path": restored_db,
        "files_verified": len(manifest.get("files", [])),
    }


def list_backups(session: Session) -> list[dict[str, Any]]:
    rows = session.execute(select(BackupHistory).order_by(BackupHistory.created_at.desc())).scalars().all()
    return [
        {
            "id": r.id,
            "backup_path": r.backup_path,
            "backup_type": r.backup_type,
            "sha256_checksum": r.sha256_checksum,
            "size_bytes": r.size_bytes,
            "integrity_verified": r.integrity_verified,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
