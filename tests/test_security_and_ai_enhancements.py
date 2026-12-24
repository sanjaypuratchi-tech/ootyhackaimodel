"""Regression tests for security hardening, file integrity, and AI model enhancements."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from beyond_the_canopy.ghost_population.cleaning import extract_archive_if_needed
from beyond_the_canopy.intelligence.ecology import (
    is_observation_sensitive,
    mask_sensitive_coordinates,
    strip_gps_from_exif,
)
from beyond_the_canopy.intelligence.unknown_detection import compute_model_disagreement
from beyond_the_canopy.logging_config import redact_secrets
from beyond_the_canopy.models.species_bank import SPECIES_BANK
from beyond_the_canopy.storage.media_store import LocalMediaStorage


def test_species_bank_has_no_duplicate_scientific_names() -> None:
    sci_names = [sp.scientific_name.strip().lower() for sp in SPECIES_BANK]
    assert len(sci_names) == len(set(sci_names)), "Duplicate scientific names split softmax mass!"
    # Verify flagship Western Ghats endemics are preserved as sensitive
    by_sci = {sp.scientific_name.lower(): sp for sp in SPECIES_BANK}
    assert by_sci["martes gwatkinsii"].is_sensitive is True
    assert by_sci["montecincla cachinnans"].is_sensitive is True


def test_local_media_storage_integrity_and_traversal_protection(tmp_path: Path) -> None:
    store = LocalMediaStorage(base_dir=tmp_path / "media")
    saved = store.save_bytes(b"fake-wildlife-image-bytes", "../../evil.jpg", category="image")
    assert saved.original_filename == "evil.jpg"
    assert saved.file_size_bytes == len(b"fake-wildlife-image-bytes")
    assert len(saved.sha256_hash) == 64
    resolved = store.resolve_path(saved.storage_key)
    assert resolved.exists()

    with pytest.raises(ValueError):
        store.resolve_path("../outside.txt")
    with pytest.raises(ValueError):
        store.save_bytes(b"", "empty.jpg", category="image")


def test_audio_embedding_extracted_does_not_cause_false_model_disagreement() -> None:
    preds = [
        SimpleNamespace(candidate_species="African Lion", decision_category="known_species"),
        SimpleNamespace(candidate_species=None, decision_category="embedding_extracted"),
    ]
    assert compute_model_disagreement(preds) == 0.0  # type: ignore[arg-type]


def test_sensitive_species_coordinate_masking_and_exif_stripping() -> None:
    obs = SimpleNamespace(scientific_name=None, species_label=None, latitude=11.4102, longitude=76.6950)
    preds = [SimpleNamespace(scientific_name="Panthera tigris", candidate_species="Bengal Tiger")]
    assert is_observation_sensitive(obs, preds, {"panthera tigris"}, {"bengal tiger"}) is True  # type: ignore[arg-type]

    lat, lon, masked = mask_sensitive_coordinates(11.4102, 76.6950, is_sensitive=True, public_view=True)
    assert masked is True
    assert (lat, lon) == (11.4, 76.7)

    cleaned = strip_gps_from_exif({"Make": "Canon", "GPSLatitude": "11.4102", "GPSLongitude": "76.6950"})
    assert "Make" in cleaned
    assert "GPSLatitude" not in cleaned
    assert "GPSLongitude" not in cleaned


def test_zip_slip_blocked_in_ghost_archive_extractor(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../escaped.txt", "pwned")
    bad_zip.write_bytes(buf.getvalue())

    with pytest.raises(ValueError, match="Unsafe archive member path"):
        extract_archive_if_needed(bad_zip, tmp_path / "raw")


def test_secret_redaction_covers_ebird_header() -> None:
    msg = "Request failed with X-eBirdApiToken: abcdef1234567890"
    assert "abcdef1234567890" not in redact_secrets(msg)


def test_system_endpoints_block_path_traversal(client) -> None:
    r1 = client.post("/api/system/backups/verify", json={"backup_path": "/etc/passwd"})
    assert r1.status_code == 403

    r2 = client.post("/api/system/datasets/discover", json={"root_path": "C:/Windows/System32"})
    assert r2.status_code == 403


def test_visual_forensics_returns_coat_markings_and_body_profile(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    from beyond_the_canopy.vision.forensics import run_visual_forensic_analysis

    arr = np.zeros((160, 240, 3), dtype=np.uint8)
    arr[40:120, 60:180] = [180, 120, 60]
    arr[60:90, 90:115] = [25, 20, 15]  # high-contrast coat marking
    img_path = tmp_path / "sample_animal.jpg"
    Image.fromarray(arr).save(img_path)

    res = run_visual_forensic_analysis(img_path, detected_bboxes=[[0.2, 0.2, 0.8, 0.8]])
    assert res["representations_generated"] == 25
    assert "coat_and_marking_signature" in res
    assert res["coat_and_marking_signature"]["pattern_classification"] in (
        "directional_stripes_or_bands",
        "spotted_or_rosette_texture",
        "uniform_or_diffuse_coat",
    )
    assert "body_silhouette_type" in res["anatomical_and_condition_module"]["external_proportions"]


def test_bioacoustic_elephant_trumpet_vs_musical_trumpet_and_monkey_resolution() -> None:
    from beyond_the_canopy.models.birdnet_adapter import _resolve_audioset_taxon

    # Exact AudioSet signature from freesound_community-elephant-trumpets-growls-6047.mp3
    elephant_events = [
        {"label": "Wind instrument, woodwind instrument", "score": 0.1608},
        {"label": "Shofar", "score": 0.123},
        {"label": "Trumpet", "score": 0.1065},
        {"label": "Music", "score": 0.1025},
        {"label": "Screaming", "score": 0.0948},
    ]
    sp, sci, conf, _lbl, _note = _resolve_audioset_taxon(
        elephant_events, peak_freq_hz=820.31, spectral_centroid_hz=1652.66
    )
    assert sp == "Asian Elephant"
    assert sci == "Elephas maximus"
    assert conf >= 0.35

    # Musical brass trumpet (high Music, no animal tags) must NOT be classified as Asian Elephant
    music_trumpet_events = [
        {"label": "Music", "score": 0.85},
        {"label": "Trumpet", "score": 0.72},
        {"label": "Brass instrument", "score": 0.61},
        {"label": "Musical instrument", "score": 0.55},
    ]
    sp_m, _sci_m, _conf_m, _lbl_m, _note_m = _resolve_audioset_taxon(
        music_trumpet_events, peak_freq_hz=520.0, spectral_centroid_hz=1200.0
    )
    assert sp_m != "Asian Elephant"

    # Exact AudioSet signature from stu9-monkey-352770.mp3
    monkey_events = [
        {"label": "Animal", "score": 0.2801},
        {"label": "Music", "score": 0.1221},
        {"label": "Domestic animals, pets", "score": 0.0825},
        {"label": "Squeak", "score": 0.077},
        {"label": "Goat", "score": 0.0749},
    ]
    sp_mk, sci_mk, conf_mk, _lbl_mk, _note_mk = _resolve_audioset_taxon(
        monkey_events, peak_freq_hz=581.4, spectral_centroid_hz=694.88
    )
    assert sp_mk == "Bonnet Macaque (Monkey)"
    assert sci_mk == "Macaca radiata"
    assert conf_mk >= 0.35


def test_observation_discard_and_clear_history_endpoints(client) -> None:
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    r1 = client.post(
        "/api/observations/upload",
        files={"file": ("sample1.png", png_bytes, "image/png")},
    )
    assert r1.status_code == 200
    obs_id = r1.json()["observation_id"]

    # Discard single sighting ("No, Discard")
    d1 = client.delete(f"/api/observations/{obs_id}")
    assert d1.status_code == 200
    assert d1.json()["deleted"] is True

    # Upload another and test Clear History
    r2 = client.post(
        "/api/observations/upload",
        files={"file": ("sample2.png", png_bytes, "image/png")},
    )
    assert r2.status_code == 200
    clr = client.delete("/api/observations")
    assert clr.status_code == 200
    assert clr.json()["cleared"] is True
    assert client.get("/api/observations").json() == []

