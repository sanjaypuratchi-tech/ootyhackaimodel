"""Automatic recursive dataset discovery, format detection, profiling, and manifest generation."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import DataProvenance, Dataset
from beyond_the_canopy.logging_config import get_logger

logger = get_logger("ingestion.discovery")

FORMAT_MAP = {
    ".csv": "csv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".xlsx": "xlsx",
    ".xls": "xlsx",
    ".db": "sqlite",
    ".sqlite": "sqlite",
    ".sqlite3": "sqlite",
    ".wav": "wav",
    ".flac": "flac",
    ".mp3": "mp3",
    ".m4a": "m4a",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".mp4": "mp4",
}

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "species_label": ("species", "common_name", "label", "class", "animal", "taxon", "vernacular_name"),
    "scientific_name": ("scientific_name", "sci_name", "binomial", "latin_name", "species_scientific"),
    "observed_at": ("timestamp", "observed_at", "datetime", "date", "event_date", "recorded_at", "time"),
    "latitude": ("latitude", "lat", "decimal_latitude", "decimallatitude", "y"),
    "longitude": ("longitude", "lon", "lng", "long", "decimal_longitude", "decimallongitude", "x"),
    "habitat": ("habitat", "biome", "ecosystem", "landcover", "environment"),
    "sensor_id": ("sensor_id", "device_id", "recorder", "camera_id", "station_id"),
    "file_path": ("file", "filename", "file_path", "filepath", "media_path", "path", "audio_file", "image_file"),
    "licence": ("licence", "license", "rights"),
    "attribution": ("attribution", "recordist", "observer", "author", "credit", "rights_holder"),
}


def detect_format_by_content(path: Path) -> str:
    """Detect format using magic bytes first, then file extension."""
    try:
        header = path.read_bytes()[:16]
    except OSError:
        return FORMAT_MAP.get(path.suffix.lower(), "unknown")

    if header.startswith(b"RIFF") and b"WAVE" in header:
        return "wav"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"ID3") or header[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if header.startswith(b"SQLite format 3"):
        return "sqlite"
    if header.startswith(b"PAR1"):
        return "parquet"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        ext = path.suffix.lower()
        return "m4a" if ext == ".m4a" else "mp4"

    return FORMAT_MAP.get(path.suffix.lower(), "unknown")


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_column_mappings(columns: list[str]) -> tuple[dict[str, str], list[str]]:
    """Infer canonical column mappings and flag ambiguous/unmapped columns."""
    normalized = {c.strip().lower().replace(" ", "_").replace("-", "_"): c for c in columns}
    mappings: dict[str, str] = {}
    used_sources: set[str] = set()

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized and normalized[alias] not in used_sources:
                mappings[canonical] = normalized[alias]
                used_sources.add(normalized[alias])
                break

    unmapped = [c for c in columns if c not in used_sources]
    return mappings, unmapped


def extract_image_metadata(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        with Image.open(path) as img:
            meta["width"] = img.width
            meta["height"] = img.height
            meta["color_mode"] = img.mode
            meta["format"] = img.format
            exif_raw = img.getexif()
            exif_clean: dict[str, Any] = {}
            if exif_raw:
                for tag_id, val in exif_raw.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    exif_clean[tag_name] = str(val)[:256]
            meta["exif"] = exif_clean
            # Check for radiometric/thermal hints
            thermal_hints = [
                k for k in exif_clean
                if any(tok in k.lower() for tok in ("thermal", "flir", "emissivity", "planck", "temperature"))
            ]
            if img.mode in ("I;16", "I;16B", "I;16L", "F") or thermal_hints:
                meta["thermal_hint"] = True
                meta["thermal_tags"] = thermal_hints
            else:
                meta["thermal_hint"] = False
    except Exception as exc:
        meta["error"] = str(exc)
    return meta


def extract_audio_metadata(path: Path, fmt: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"format": fmt}
    if fmt == "wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                channels = wf.getnchannels()
                meta["sample_rate_hz"] = sr
                meta["channels"] = channels
                meta["duration_sec"] = round(frames / float(sr), 4) if sr > 0 else 0.0
                meta["sample_width_bytes"] = wf.getsampwidth()
                meta["is_ultrasonic"] = sr >= 96000
        except Exception as exc:
            meta["error"] = str(exc)
    return meta


@dataclass
class DiscoveryManifest:
    dataset_name: str
    root_path: str
    total_files: int = 0
    formats_detected: dict[str, int] = field(default_factory=dict)
    duplicate_files: list[dict[str, str]] = field(default_factory=list)
    tabular_profiles: list[dict[str, Any]] = field(default_factory=list)
    media_profiles: list[dict[str, Any]] = field(default_factory=list)
    species_detected: list[str] = field(default_factory=list)
    scientific_names_detected: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "root_path": self.root_path,
            "total_files": self.total_files,
            "formats_detected": self.formats_detected,
            "duplicate_file_count": len(self.duplicate_files),
            "duplicate_files": self.duplicate_files[:100],
            "tabular_profiles": self.tabular_profiles,
            "media_profiles": self.media_profiles[:200],
            "species_detected": sorted(set(self.species_detected))[:200],
            "scientific_names_detected": sorted(set(self.scientific_names_detected))[:200],
            "warnings": self.warnings,
        }


def _profile_csv(path: Path) -> dict[str, Any]:
    profile: dict[str, Any] = {"file": str(path), "format": "csv"}
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            mappings, unmapped = infer_column_mappings(columns)
            missing_counts: Counter[str] = Counter()
            row_count = 0
            duplicate_rows = 0
            seen_rows: set[str] = set()
            species_vals: set[str] = set()
            sci_vals: set[str] = set()

            for row in reader:
                row_count += 1
                row_sig = hashlib.md5(
                    json.dumps(row, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()
                if row_sig in seen_rows:
                    duplicate_rows += 1
                else:
                    seen_rows.add(row_sig)
                for col in columns:
                    val = row.get(col)
                    if val is None or str(val).strip() == "":
                        missing_counts[col] += 1
                if "species_label" in mappings and row.get(mappings["species_label"]):
                    species_vals.add(str(row[mappings["species_label"]]).strip())
                if "scientific_name" in mappings and row.get(mappings["scientific_name"]):
                    sci_vals.add(str(row[mappings["scientific_name"]]).strip())
                if row_count >= 5000:
                    break

            profile.update(
                {
                    "row_count_sampled": row_count,
                    "columns": columns,
                    "inferred_mappings": mappings,
                    "unmapped_columns": unmapped,
                    "missing_value_counts": dict(missing_counts),
                    "duplicate_row_count": duplicate_rows,
                    "species_detected": sorted(species_vals)[:50],
                    "scientific_names_detected": sorted(sci_vals)[:50],
                }
            )
    except Exception as exc:
        profile["error"] = str(exc)
    return profile


def _profile_json_or_jsonl(path: Path, fmt: str) -> dict[str, Any]:
    profile: dict[str, Any] = {"file": str(path), "format": fmt}
    try:
        records: list[dict[str, Any]] = []
        if fmt == "jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for idx, line in enumerate(fh):
                    if idx >= 1000:
                        break
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            records.append(obj)
        else:
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, list):
                records = [r for r in raw[:1000] if isinstance(r, dict)]
            elif isinstance(raw, dict):
                records = [raw]

        cols = sorted({k for rec in records for k in rec.keys()})
        mappings, unmapped = infer_column_mappings(cols)
        profile.update(
            {
                "record_count_sampled": len(records),
                "columns": cols,
                "inferred_mappings": mappings,
                "unmapped_columns": unmapped,
            }
        )
    except Exception as exc:
        profile["error"] = str(exc)
    return profile


def _profile_sqlite(path: Path) -> dict[str, Any]:
    profile: dict[str, Any] = {"file": str(path), "format": "sqlite", "tables": {}}
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables[:30]:
            safe_tbl = str(tbl).replace('"', '""')
            cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{safe_tbl}")').fetchall()]
            count = cur.execute(f'SELECT COUNT(*) FROM "{safe_tbl}"').fetchone()[0]
            profile["tables"][tbl] = {"columns": cols, "row_count": count}
        conn.close()
    except Exception as exc:
        profile["error"] = str(exc)
    return profile


def discover_dataset(
    root_dir: str | Path,
    dataset_name: str | None = None,
    session: Session | None = None,
    custom_column_mappings: dict[str, str] | None = None,
    licence: str | None = None,
    attribution: str | None = None,
) -> tuple[DiscoveryManifest, Dataset | None]:
    """Recursively discover files in any directory structure without assuming class folders."""
    root = Path(root_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    manifest = DiscoveryManifest(
        dataset_name=dataset_name or root.name,
        root_path=str(root),
    )

    fmt_counter: Counter[str] = Counter()
    seen_hashes: dict[str, str] = {}

    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    for file_path in files:
        if any(part.startswith(".") or part == "__pycache__" for part in file_path.parts):
            continue
        manifest.total_files += 1
        fmt = detect_format_by_content(file_path)
        fmt_counter[fmt] += 1

        try:
            fhash = compute_file_hash(file_path)
            if fhash in seen_hashes:
                manifest.duplicate_files.append(
                    {"file": str(file_path), "duplicate_of": seen_hashes[fhash], "sha256": fhash}
                )
            else:
                seen_hashes[fhash] = str(file_path)
        except OSError as exc:
            manifest.warnings.append(f"Could not hash {file_path.name}: {exc}")
            fhash = ""

        if fmt == "csv":
            prof = _profile_csv(file_path)
            if custom_column_mappings and "inferred_mappings" in prof:
                prof["inferred_mappings"].update(custom_column_mappings)
            manifest.tabular_profiles.append(prof)
            manifest.species_detected.extend(prof.get("species_detected", []))
            manifest.scientific_names_detected.extend(prof.get("scientific_names_detected", []))
        elif fmt in ("json", "jsonl"):
            prof = _profile_json_or_jsonl(file_path, fmt)
            manifest.tabular_profiles.append(prof)
        elif fmt == "sqlite":
            manifest.tabular_profiles.append(_profile_sqlite(file_path))
        elif fmt in ("jpeg", "png", "tiff"):
            img_meta = extract_image_metadata(file_path)
            img_meta.update({"file": str(file_path), "format": fmt, "sha256": fhash})
            manifest.media_profiles.append(img_meta)
        elif fmt in ("wav", "flac", "mp3", "m4a"):
            aud_meta = extract_audio_metadata(file_path, fmt)
            aud_meta.update({"file": str(file_path), "sha256": fhash})
            manifest.media_profiles.append(aud_meta)

    manifest.formats_detected = dict(fmt_counter)

    dataset_record: Dataset | None = None
    if session is not None:
        inferred_map = (
            manifest.tabular_profiles[0].get("inferred_mappings", {})
            if manifest.tabular_profiles
            else (custom_column_mappings or {})
        )
        dataset_record = Dataset(
            name=manifest.dataset_name,
            root_path=manifest.root_path,
            source_type="local_discovery",
            file_count=manifest.total_files,
            formats_detected=manifest.formats_detected,
            column_mappings=inferred_map,
            quality_summary={
                "duplicate_file_count": len(manifest.duplicate_files),
                "warnings": manifest.warnings,
            },
            licence=licence,
            attribution=attribution,
        )
        session.add(dataset_record)
        session.flush()
        session.add(
            DataProvenance(
                entity_type="dataset",
                entity_id=dataset_record.id,
                source_name=manifest.dataset_name,
                original_uri=manifest.root_path,
                licence=licence,
                attribution=attribution,
                transformations=["recursive_discovery", "format_detection", "schema_inference"],
            )
        )
        session.flush()

    return manifest, dataset_record
