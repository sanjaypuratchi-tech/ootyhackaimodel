"""Structured logging with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone


_SECRET_ENV_KEYS = ("ADAPTION_API_KEY", "EBIRD_API_KEY", "XENOCANTO_API_KEY")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_API_KEY_RE = re.compile(r"((?:api[_-]?key|x-ebirdapitoken)[\s=:\"']+)[A-Za-z0-9._\-]{6,}", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    if not text:
        return text
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", text)
    redacted = _API_KEY_RE.sub(r"\1[REDACTED]", redacted)
    for key in _SECRET_ENV_KEYS:
        val = os.getenv(key, "")
        if val and len(val) >= 6:
            redacted = redacted.replace(val, "[REDACTED]")
    return redacted


class SecretRedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("beyond_the_canopy")
    if root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(SecretRedactingFormatter())
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"beyond_the_canopy.{name}")
