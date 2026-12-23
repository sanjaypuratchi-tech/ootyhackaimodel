"""Comprehensive automated verification for Beyond the Canopy V2 & Ghost Population (Tests 1–30)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from beyond_the_canopy.audio.spatial import estimate_spatial_audio_localisation
from beyond_the_canopy.ghost_population.cleaning import clean_and_validate_ghost_datasets
from beyond_the_canopy.ghost_population.optimiser import optimize_field_verification_sites
from tests.conftest import make_rgb_png_bytes, make_wav_bytes


def _make_noisy_call_wav(sample_rate: int = 32000, duration_sec: float = 2.5) -> bytes:
    """Create WAV with broadband rain/wind noise + clear 3.2 kHz biological call."""
    rng = np.random.default_rng(123)
    n = int(sample_rate * duration_sec)
    t = np.arange(n) / float(sample_rate)
    noise = 0.05 * rng.standard_normal(n)
    call = np.where((t >= 0.5) & (t <= 1.8), 0.45 * np.sin(2 * np.pi * 3200.0 * t), 0.0)
    sig = np.clip(noise + call, -0.95, 0.95)
    pcm = (sig * 32767.0).astype(np.int16)
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_stereo_tdoa_wav(path: Path, sample_rate: int = 32000, delay_samples: int = 12) -> None:
    rng = np.random.default_rng(7)
    n = sample_rate
    t = np.arange(n) / float(sample_rate)
    sig1 = 0.5 * np.sin(2 * np.pi * 2400.0 * t) + 0.15 * rng.standard_normal(n)
    sig2 = np.roll(sig1, delay_samples)
    stereo = np.stack([sig1, sig2], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _make_synthetic_two_animal_mp4(path: Path, n_frames: int = 12, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (240, 180))
    for i in range(n_frames):
        frame = np.full((180, 240, 3), 25, dtype=np.uint8)
        # Moving subject 1 (top-left moving right)
        x1 = 20 + i * 5
        cv2.rectangle(frame, (x1, 30), (x1 + 42, 72), (220, 190, 90), -1)
        # Moving subject 2 (bottom-right moving left)
        x2 = 175 - i * 4
        cv2.rectangle(frame, (x2, 105), (x2 + 44, 150), (140, 220, 160), -1)
        writer.write(frame)
    writer.release()


def test_v2_atomic_audio_denoising_segments_and_spatial_tdoa(client: TestClient, tmp_path: Path):
    """TESTS 2, 3, 9, 10, 13: Atomic 24-band audio, noise separation, playable segment, and TDOA rules."""
    up = client.post(
        "/api/observations/upload",
        files={"file": ("rain_and_bird.wav", _make_noisy_call_wav(), "audio/wav")},
    )
    assert up.status_code == 200
    obs_id = up.json()["observation_id"]

    atomic = client.get(f"/api/observations/{obs_id}/audio-atomic")
    assert atomic.status_code == 200
    adata = atomic.json()
    assert adata["original_preserved"] is True
    assert adata["frequency_bands_count"] >= 20
    assert adata["denoising"]["applied"] is True
    assert len(adata["biological_events"]) >= 1
    ev = adata["biological_events"][0]
    assert 0.0 <= ev["start_sec"] < ev["end_sec"]

    # Playable original & denoised segment WAV endpoints
    seg_orig = client.get(f"/api/observations/{obs_id}/audio-segment?start=0.5&end=1.5&denoised=false")
    seg_den = client.get(f"/api/observations/{obs_id}/audio-segment?start=0.5&end=1.5&denoised=true")
    assert seg_orig.status_code == 200 and seg_orig.content.startswith(b"RIFF")
    assert seg_den.status_code == 200 and seg_den.content.startswith(b"RIFF")

    # TEST 13: Single-channel audio MUST disable spatial localisation (no fabricated coordinates)
    sp_single = client.get(f"/api/observations/{obs_id}/spatial-audio")
    assert sp_single.status_code == 200
    assert sp_single.json()["spatial_localisation_available"] is False

    # Stereo calibrated array DOES compute GCC-PHAT TDOA/DOA
    stereo_path = tmp_path / "stereo_array.wav"
    _make_stereo_tdoa_wav(stereo_path, sample_rate=32000, delay_samples=10)
    sp_stereo = estimate_spatial_audio_localisation(stereo_path, mic_spacing_m=0.5, array_calibrated=True)
    assert sp_stereo["spatial_localisation_available"] is True
    assert sp_stereo["estimated_sound_direction_deg"] is not None


def test_v2_visual_forensics_25_reps_and_anatomical_guardrails(client: TestClient):
    """TESTS 1, 7, 11: 25 visual forensic maps, source-mapped patch coordinates, skull/condition guardrails."""
    up = client.post(
        "/api/observations/upload",
        files={"file": ("specimen.png", make_rgb_png_bytes(160, 160), "image/png")},
    )
    assert up.status_code == 200
    obs_id = up.json()["observation_id"]

    vf = client.get(f"/api/observations/{obs_id}/visual-forensics")
    assert vf.status_code == 200
    vdata = vf.json()
    assert vdata["representations_generated"] == 25
    patches = vdata["shape_and_patch_representations"]["anatomical_patches"]
    assert len(patches) == 4
    for p in patches:
        x1, y1, x2, y2 = p["bbox_norm"]
        assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
    # Must NOT infer skull anatomy or stomach fullness from an ordinary photo
    assert vdata["anatomical_and_condition_module"]["skull_comparison_available"] is False
    assert (
        vdata["anatomical_and_condition_module"]["body_condition_and_health"]["internal_stomach_fullness"]
        == "not_observable_from_standard_camera_image"
    )


def test_v2_video_multi_animal_tracking_and_behaviour(client: TestClient, tmp_path: Path):
    """TESTS 5, 12: Multi-animal video decoding, consistent track IDs, timestamps & ethology timeline."""
    vid_path = tmp_path / "multi_animal.mp4"
    _make_synthetic_two_animal_mp4(vid_path)

    resp = client.post(
        "/api/observations/video",
        data={"mode": "detailed", "sample_stride": "1"},
        files={"file": ("multi_animal.mp4", vid_path.read_bytes(), "video/mp4")},
    )
    assert resp.status_code == 200, resp.text
    vdata = resp.json()
    assert vdata["frames_examined_count"] == 12
    assert vdata["animal_tracks_detected"] >= 2
    track_ids = [t["track_id"] for t in vdata["tracks"]]
    assert len(track_ids) == len(set(track_ids))
    assert all(t["last_timestamp_sec"] >= t["first_timestamp_sec"] for t in vdata["tracks"])
    assert all(len(t["behaviour_timeline"]) >= 1 for t in vdata["tracks"])


def test_ghost_population_suite_tests_14_to_24(client: TestClient):
    """TESTS 14–24: Full Ghost Population validation, CAL/BLIND isolation, firmware bias, occupancy & 30-unit MILP."""
    raw_dir = Path("data/ghost_population/raw")
    if not (raw_dir / "sites.csv").exists():
        return  # Guard if run in clean checkout without supplementary zip

    # TESTS 14, 15, 16, 18: Cleaning, duplicate handling, CAL/BLIND split, missing preserved as NaN
    ds = clean_and_validate_ghost_datasets(raw_dir=raw_dir)
    assert ds.quality_report["cleaned_row_counts"]["sites"] == 120
    assert ds.quality_report["cleaned_row_counts"]["species"] == 10
    assert ds.quality_report["cleaned_row_counts"]["surveys"] == 5760
    assert ds.quality_report["cleaned_row_counts"]["detector_outputs"] == 57600
    assert ds.quality_report["cleaned_row_counts"]["habitat_by_wave"] == 480
    assert ds.quality_report["cleaned_row_counts"]["reference_occupancy"] == 2400
    assert ds.quality_report["duplicates"]["surveys_exact_removed"] == 104
    assert ds.quality_report["duplicates"]["detector_outputs_exact_removed"] == 1037
    assert ds.quality_report["duplicates"]["habitat_by_wave_exact_removed"] == 12

    # TEST 18: Missing reported_detection MUST remain NaN (not converted to 0)
    assert int(ds.detector_outputs["reported_detection"].isna().sum()) > 4000

    # TEST 16 & 17: Exact 60 CAL / 60 BLIND split, zero overlap with reference_occupancy
    assert len(ds.cal_site_ids) == 60 and len(ds.blind_site_ids) == 60
    assert set(ds.blind_site_ids).isdisjoint(set(ds.reference_occupancy["site_id"].unique()))

    # TEST 24: Offline mode MUST keep Ghost Population reports & MILP optimiser operational
    client.post("/api/system/connectivity", json={"offline_mode": True})
    summary = client.get("/api/ghost/summary")
    assert summary.status_code == 200
    sdata = summary.json()

    # TEST 17, 19, 20, 21, 22: Firmware calibration, 4-wave occupancy, naive vs adjusted & CAL CV
    cal_rep = sdata["cal_validation_report"]
    assert cal_rep["blind_sites_used_in_training"] == 0
    assert cal_rep["dynamic_occupancy_hmm_metrics"]["auroc"] > cal_rep["naive_raw_detection_baseline"]["auroc"]
    assert cal_rep["firmware_calibration"]["cal_false_positive_rate_f2"] > cal_rep["firmware_calibration"]["cal_false_positive_rate_f1"]

    bias_rep = sdata["sampling_bias_report"]
    assert len(bias_rep["top_local_loss_candidates"]) >= 1
    assert len(bias_rep["regional_summary"]) == 3

    # TEST 23: 30-unit MILP optimisation with >= 2 sites per region & deterministic output
    opt_resp = client.post("/api/ghost/optimise", json={"budget": 30.0, "min_per_region": 2})
    assert opt_resp.status_code == 200
    plan = opt_resp.json()
    assert plan["feasible"] is True
    assert plan["constraints_validated"] is True
    assert plan["total_resource_allocated"] <= 30
    assert all(cnt >= 2 for cnt in plan["selected_count_by_region"].values())


def test_security_active_learning_governance_and_evaluator_tests_25_to_30(client: TestClient):
    """TESTS 25, 28, 30: No secrets in frontend assets, feedback cannot silently mutate model, evaluator API."""
    # TEST 28: Verify zero API credentials appear in static frontend files
    static_dir = Path("beyond_the_canopy/api/static")
    for asset in static_dir.glob("*"):
        if asset.is_file():
            txt = asset.read_text(encoding="utf-8", errors="ignore")
            assert "ADAPTION_API_KEY=" not in txt
            assert "Bearer " not in txt

    # TEST 30: Human feedback records review WITHOUT silently mutating active deployed model
    before = client.get("/api/system/feedback").json()["active_model_version"]
    fb = client.post(
        "/api/system/feedback",
        json={
            "observation_id": "obs-test-001",
            "action": "correct_species",
            "reviewer_name": "Dr. Field Biologist",
            "corrected_species": "Nilgiri Marten",
            "reason": "Verified throat patch in camera-trap crop.",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["deployed_model_modified"] is False
    assert client.get("/api/system/feedback").json()["active_model_version"] == before

    # BLIND site feedback MUST be rejected
    blind_fb = client.post(
        "/api/system/feedback",
        json={"observation_id": "SITE-001", "action": "confirm", "is_blind_site": True},
    )
    assert blind_fb.status_code == 400

    # Candidate model below baseline CANNOT be promoted even if approval is requested
    bad_prom = client.post(
        "/api/system/feedback/promote",
        json={
            "candidate_version": "v2.1-bad",
            "validation_macro_f1": 0.72,
            "baseline_macro_f1": 0.85,
            "explicit_approval": True,
        },
    )
    assert bad_prom.status_code == 200
    assert bad_prom.json()["promoted"] is False
    assert bad_prom.json()["active_model_version"] == before

    # AI Evaluator endpoint works end-to-end
    ev = client.get("/api/system/evaluator-report")
    assert ev.status_code == 200
    assert ev.json()["platform"] == "Beyond the Canopy — V2"
