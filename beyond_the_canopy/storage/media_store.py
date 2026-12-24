"""Secure local media storage with SHA-256 hashing, size limits, and path-traversal protection."""

from __future__ import annotations

import hashlib
import mimetypes
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from beyond_the_canopy.config import get_settings

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_category(category: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (category or "general").strip().lower()).strip("._")
    return cleaned or "general"


def _sanitize_extension(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext and re.fullmatch(r"\.[a-z0-9]{1,10}", ext):
        return ext
    return ".bin"


@dataclass(frozen=True)
class StoredMedia:
    original_filename: str
    storage_key: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    path: Path


class LocalMediaStorage:
    """Stores uploaded media files inside the configured local storage directory safely."""

    def __init__(self, base_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_dir = (base_dir or settings.storage_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = settings.max_upload_bytes

    def save_bytes(
        self,
        content: bytes,
        filename: str,
        category: str = "general",
    ) -> StoredMedia:
        if not content:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise ValueError(f"Uploaded file exceeds maximum allowed size of {max_mb} MB.")

        original_name = Path(filename or "upload.bin").name or "upload.bin"
        safe_cat = _sanitize_category(category)
        safe_ext = _sanitize_extension(original_name)
        sha256_hex = hashlib.sha256(content).hexdigest()

        subdir = (self.base_dir / safe_cat).resolve()
        if subdir != self.base_dir and self.base_dir not in subdir.parents:
            raise ValueError("Invalid storage category.")
        subdir.mkdir(parents=True, exist_ok=True)

        unique_name = f"{sha256_hex[:16]}_{uuid.uuid4().hex[:8]}{safe_ext}"
        target_path = (subdir / unique_name).resolve()
        if self.base_dir not in target_path.parents:
            raise ValueError("Resolved storage path escapes storage root.")

        target_path.write_bytes(content)
        storage_key = target_path.relative_to(self.base_dir).as_posix()
        mime_type = mimetypes.guess_type(original_name)[0] or "application/octet-stream"

        return StoredMedia(
            original_filename=original_name,
            storage_key=storage_key,
            mime_type=mime_type,
            file_size_bytes=len(content),
            sha256_hash=sha256_hex,
            path=target_path,
        )

    def resolve_path(self, storage_key: str) -> Path:
        if not storage_key or storage_key.startswith(("/", "\\")) or ".." in Path(storage_key).parts:
            raise ValueError("Invalid storage key.")
        resolved = (self.base_dir / storage_key).resolve()
        if self.base_dir not in resolved.parents:
            raise ValueError("Invalid storage key: path escapes storage directory.")
        return resolved
