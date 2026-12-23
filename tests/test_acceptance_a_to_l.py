"""Automated verification of Mandatory Acceptance Tests A through L + core platform capabilities."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from beyond_the_canopy.connectors.gbif import GBIFConnector
from beyond_the_canopy.db.database import session_scope
from beyond_the_canopy.db.models import Species
from beyond_the_canopy.ingestion.discovery import discover_dataset
from beyond_the_canopy.intelligence.ecology import mask_sensitive_coordinates
from beyond_the_canopy.intelligence.evaluation import evaluate_predictions, group_aware_split
from beyond_the_canopy.services.backup import create_timestamped_backup, verify_and_restore_backup
from tests.conftest import (
    make_radiometric_thermal_tiff_bytes,
    make_rgb_png_bytes,
    make_wav_bytes,
)


def test_a_ordinary_wildlife_image_without_class_folder(client: TestClient):
    """TEST A: Upload ordinary wildlife image without class-folder structure."""
    resp = client.post(
        "/api/observations/upload",
        files={"file": ("field_photo_001.png", make_rgb_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["modality"] == "image"
    assert data["media_type"] == "image_rgb"
    assert len(data["predictions"]) >= 1
    assert data["features"]["width"] == 128
    assert data["features"]["quality_score"] > 0.0
    assert "wildlife_vision_adapter" in [r["model_name"] for r in data["model_runs"]]


def test_b_wildlife_audio_local_birdnet_with_timestamps(client: TestClient):
    """TEST B: Upload wildlife audio recording; BirdNET adapter runs locally with timestamps."""
    resp = client.post(
        "/api/observations/upload",
        files={"file": ("canopy_call.wav", make_wav_bytes(freq_hz=3200.0, duration_sec=3.5), "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["modality"] == "audio"
    model_names = [r["model_name"] for r in data["model_runs"]]
    assert "birdnet_analyzer" in model_names
    assert "perch_hoplite" in model_names
    birdnet_preds = [p for p in data["predictions"] if p["model_name"] == "birdnet_analyzer"]
    assert len(birdnet_preds) >= 1
    assert birdnet_preds[0]["start_time_sec"] is not None
    assert birdnet_preds[0]["end_time_sec"] is not None

    # Spectrogram endpoint also works locally
    spec = client.get(f"/api/observations/{data['observation_id']}/spectrogram")
    assert spec.status_code == 200
    assert spec.json()["sample_rate_hz"] == 32000


def test_c_offline_mode_keeps_local_inference_operational(client: TestClient):
    """TEST C: Disable internet access (OFFLINE MODE); local inference remains functional."""
    toggle = client.post("/api/system/connectivity", json={"offline_mode": True})
    assert toggle.status_code == 200
    assert toggle.json()["mode"] == "OFFLINE"

    img_resp = client.post(
        "/api/observations/upload",
        files={"file": ("offline_img.png", make_rgb_png_bytes(seed=7), "image/png")},
    )
    aud_resp = client.post(
        "/api/observations/upload",
        files={"file": ("offline_aud.wav", make_wav_bytes(freq_hz=2400.0), "audio/wav")},
    )
    assert img_resp.status_code == 200
    assert aud_resp.status_code == 200

    # External connector gracefully returns offline_cache without crashing
    conn = client.get("/api/connectors/gbif/search?q=Turdus")
    assert conn.status_code == 200
    assert conn.json()["status"] == "offline_cache"


def test_d_unfamiliar_observation_flags_uncertainty_without_forcing_species(client: TestClient):
    """TEST D: Unfamiliar observation is flagged for uncertainty without fabricating a known species."""
    resp = client.post(
        "/api/observations/upload",
        files={"file": ("unfamiliar_call.wav", make_wav_bytes(freq_hz=5100.0), "audio/wav")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["unknown_observation_id"] is not None
    assert data["research_case_id"] is not None
    assert data["uncertainty"]["flagged_for_research_centre"] is True
    assert all(p["candidate_species"] is None for p in data["predictions"])


def test_e_two_similar_unfamiliar_acoustic_observations_compare_and_cluster(client: TestClient):
    """TEST E: Upload two similar unfamiliar acoustic observations -> similarity search & clustering."""
    r1 = client.post(
        "/api/observations/upload",
        files={"file": ("unk_a.wav", make_wav_bytes(freq_hz=4200.0, duration_sec=2.0), "audio/wav")},
    ).json()
    r2 = client.post(
        "/api/observations/upload",
        files={"file": ("unk_b.wav", make_wav_bytes(freq_hz=4220.0, duration_sec=2.0), "audio/wav")},
    ).json()

    sim = client.get(f"/api/research/similarity/{r1['observation_id']}")
    assert sim.status_code == 200
    matches = sim.json()["matches"]
    assert any(m["observation_id"] == r2["observation_id"] and m["similarity"] > 0.9 for m in matches)

    cl = client.post("/api/research/cluster", json={"modality": "audio", "min_cluster_size": 2})
    assert cl.status_code == 200
    assert cl.json()["clusters_created"] >= 1
    obs_ids = cl.json()["clusters"][0]["observation_ids"]
    assert r1["observation_id"] in obs_ids and r2["observation_id"] in obs_ids


def test_f_image_only_observation_does_not_fail_without_audio(client: TestClient):
    """TEST F: Image-only observation succeeds without audio or habitat metadata."""
    resp = client.post(
        "/api/observations/upload",
        files={"file": ("solo_image.png", make_rgb_png_bytes(seed=99), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "coordinates" in data["missing_metadata"]
    assert "habitat" in data["missing_metadata"]

    fuse = client.post(f"/api/observations/{data['observation_id']}/fuse")
    assert fuse.status_code == 200
    assert "audio" in fuse.json()["missing_modalities"]
    assert fuse.json()["modalities_present"] == ["image"]


def test_g_sensor_telemetry_saved_as_sensor_only_not_animal(client: TestClient):
    """TEST G: Sensor telemetry without wildlife media is saved as sensor_only, never classified as an animal."""
    resp = client.post(
        "/api/sensors/events",
        json={
            "sensor_id": "ENV-STATION-01",
            "sensor_type": "environmental_sensor",
            "measurement_type": "temperature",
            "measurement_value": 24.6,
            "unit": "C",
            "latitude": 11.4,
            "longitude": 76.7,
            "calibration_metadata": {"offset_c": 0.1},
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["decision_category"] == "sensor_only"
    obs = client.get(f"/api/observations/{data['observation_id']}").json()
    assert obs["modality"] == "sensor"
    assert obs["predictions"][0]["decision_category"] == "sensor_only"
    assert obs["predictions"][0]["candidate_species"] is None


def test_h_thermal_imagery_handled_by_thermal_adapter_not_rgb(client: TestClient):
    """TEST H: Radiometric thermal TIFF is processed by ThermalVisionAdapter, never misrepresented as RGB."""
    resp = client.post(
        "/api/observations/upload",
        data={"modality": "thermal"},
        files={"file": ("night_thermal.tiff", make_radiometric_thermal_tiff_bytes(), "image/tiff")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["modality"] == "thermal"
    assert data["media_type"] == "thermal"
    assert [r["model_name"] for r in data["model_runs"]] == ["thermal_vision_adapter"]
    assert data["features"]["is_radiometric"] is True
    assert len(data["features"]["hotspot_regions"]) >= 1
    assert 35.0 <= data["features"]["max_temp_c"] <= 39.0
    assert data["predictions"][0]["candidate_species"] is None


def test_i_adaption_disabled_local_models_and_dashboard_keep_working(client: TestClient):
    """TEST I: With ADAPTION_API_KEY unset, local models and dashboard remain fully operational."""
    hc = client.get("/api/system/adaption/health")
    assert hc.status_code == 200
    assert hc.json()["configured"] is False
    assert hc.json()["local_fallback_available"] is True

    dash = client.get("/api/system/dashboard")
    assert dash.status_code == 200
    assert dash.json()["config"]["adaption_configured"] is False

    # Creating an experiment falls back gracefully to local_fallback
    exp = client.post(
        "/api/system/adaption/experiments",
        json={"experiment_name": "local_audio_exp", "task_type": "audio_bioacoustics", "user_upload_approved": False},
    )
    assert exp.status_code == 200
    assert exp.json()["workflow_type"] == "local_fallback"


def test_j_register_sensor_and_import_sensor_csv(client: TestClient):
    """TEST J: Register an ultrasonic sensor and import a sensor CSV preserving calibration metadata."""
    reg = client.post(
        "/api/sensors/devices",
        json={
            "sensor_id": "BAT-ULTRA-01",
            "sensor_type": "ultrasonic_microphone",
            "device_manufacturer": "Wildlife Acoustics",
            "device_model": "SM4BAT",
            "sample_rate_hz": 256000,
            "min_frequency_hz": 16000,
            "max_frequency_hz": 120000,
            "calibration_metadata": {"gain_db": 12},
        },
    )
    assert reg.status_code == 200, reg.text
    assert reg.json()["adapter_name"] == "ultrasonic_audio_adapter"
    assert reg.json()["is_physically_connected"] is False

    csv_content = (
        "sensor_id,sensor_type,timestamp,latitude,longitude,measurement_type,measurement_value,unit,calibration_metadata\n"
        'ENV-02,environmental_sensor,2026-12-01T10:00:00Z,11.41,76.72,humidity,78.5,%,{"cal_date":"2026-11-01"}\n'
        'SONAR-01,active_sonar_ranging,2026-12-01T10:05:00Z,11.41,76.72,echo_distance,4.2,m,{"beam_deg":15}\n'
    )
    imp = client.post(
        "/api/sensors/import-csv",
        files={"file": ("field_sensors.csv", csv_content.encode("utf-8"), "text/csv")},
    )
    assert imp.status_code == 200, imp.text
    assert imp.json()["imported_count"] == 2

    readings = client.get("/api/sensors/readings").json()
    assert any(r["sensor_id"] == "ENV-02" and r["calibration_metadata"].get("cal_date") == "2026-11-01" for r in readings)


def test_k_unknown_species_research_centre_cases_and_lifecycle(client: TestClient):
    """TEST K: Unknown Species Research Centre displays cases, novelty, evidence, and supports review lifecycle."""
    up = client.post(
        "/api/observations/upload",
        files={"file": ("mystery_vocalization.wav", make_wav_bytes(freq_hz=6400.0), "audio/wav")},
    ).json()
    case_id = up["research_case_id"]
    assert case_id is not None

    rc = client.get("/api/research/cases")
    assert rc.status_code == 200
    cases = rc.json()["cases"]
    assert any(c["id"] == case_id and c["unknown_observation"]["novelty_score"] > 0.5 for c in cases)

    patch = client.patch(
        f"/api/research/cases/{case_id}",
        json={
            "status": "EXPERT_INVESTIGATION",
            "outcome": "requires_specialist_investigation",
            "reviewer_name": "Dr. A. Biologist",
            "notes": "Distinctive 6.4 kHz harmonic contour; comparing with regional Xeno-canto reference calls.",
        },
    )
    assert patch.status_code == 200
    assert patch.json()["status"] == "EXPERT_INVESTIGATION"
    assert patch.json()["outcome"] == "requires_specialist_investigation"


def test_l_data_attribution_and_provenance_preserved(client: TestClient):
    """TEST L: External dataset records retain original source, licence, and attribution metadata."""
    with session_scope() as session:
        conn = GBIFConnector(enabled=True)
        conn.upsert_record(
            session=session,
            external_id="GBIF-998877",
            scientific_name="Turdus merula",
            common_name="Common Blackbird",
            latitude=51.5,
            longitude=-0.12,
            licence="CC-BY-4.0",
            attribution="British Trust for Ornithology",
            source_url="https://www.gbif.org/occurrence/998877",
            is_scientifically_verified=True,
            payload={"country": "GB"},
        )

    prov = client.get("/api/provenance").json()
    assert any(
        p["source_name"] == "gbif"
        and p["licence"] == "CC-BY-4.0"
        and p["attribution"] == "British Trust for Ornithology"
        for p in prov
    )


def test_additional_core_capabilities(client: TestClient, test_env: Path):
    """Verify ultrasonic preservation, dataset discovery, evaluation metrics, coordinate masking, and backup integrity."""
    # 1. Ultrasonic audio preserves 192 kHz sample rate
    ultra = client.post(
        "/api/observations/upload",
        files={"file": ("bat_192k.wav", make_wav_bytes(freq_hz=45000.0, duration_sec=0.2, sample_rate=192000), "audio/wav")},
    ).json()
    assert ultra["features"]["sample_rate_hz"] == 192000
    assert ultra["features"]["is_ultrasonic"] is True

    # 2. Recursive dataset discovery on unstructured directory
    ds_dir = test_env / "unstructured_ds"
    (ds_dir / "nested").mkdir(parents=True)
    (ds_dir / "meta.csv").write_text(
        "species,sci_name,lat,lon\nIndian Robin,Copsychus fulicatus,11.4,76.7\n",
        encoding="utf-8",
    )
    (ds_dir / "nested" / "sample.png").write_bytes(make_rgb_png_bytes())
    with session_scope() as session:
        manifest, ds = discover_dataset(ds_dir, session=session, licence="CC0-1.0")
        assert manifest.total_files == 2
        assert "csv" in manifest.formats_detected and "png" in manifest.formats_detected
        assert ds is not None

    # 3. Sensitive species coordinate masking
    lat, lon, masked = mask_sensitive_coordinates(11.4567, 76.7891, is_sensitive=True, public_view=True)
    assert masked is True and lat == 11.5 and lon == 76.8

    # 4. Evaluation module (closed-set + open-set unknown rejection + group-aware split)
    eval_res = evaluate_predictions(
        y_true=["sp_a", "sp_a", "sp_b", "UNKNOWN", "UNKNOWN"],
        y_pred=["sp_a", "sp_b", "sp_b", "UNKNOWN", "sp_a"],
        confidences=[0.9, 0.6, 0.85, 0.2, 0.5],
        novelty_scores=[0.1, 0.3, 0.15, 0.88, 0.72],
    )
    assert 0.0 <= eval_res["macro_f1"] <= 1.0
    assert eval_res["unknown_detection"]["unknown_rejection_recall"] == 1.0

    splits = group_aware_split(
        sample_ids=["s1", "s2", "s3", "s4", "s5", "s6"],
        groups=["g1", "g1", "g2", "g2", "g3", "g4"],
    )
    assert set(splits["train"]).isdisjoint(splits["test"])

    # 5. Timestamped backup + integrity verification
    with session_scope() as session:
        bkp = create_timestamped_backup(session, backup_type="test")
        bkp_path = bkp.backup_path
    verify = verify_and_restore_backup(bkp_path, restore_db_target=test_env / "restored.db")
    assert verify["verified"] is True
    assert (test_env / "restored.db").exists()

    # 6. Biogeography, native range & migration check (Ooty/Nilgiris coordinates)
    native = client.get("/api/ecology/species-lookup?name=Nilgiri%20Tahr&latitude=11.41&longitude=76.70")
    assert native.status_code == 200
    assert native.json()["location_status"] == "native_to_area"

    outside = client.get("/api/ecology/species-lookup?name=African%20Bush%20Elephant&latitude=11.41&longitude=76.70")
    assert outside.status_code == 200
    assert outside.json()["location_status"] == "outside_natural_range"
    assert outside.json()["distance_to_native_range_km"] > 2000
    assert "Sub-Saharan Africa" in outside.json()["native_regions"]
