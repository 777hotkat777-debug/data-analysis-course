from fastapi.testclient import TestClient

from src.api.main import app

VALID = {"country": "Brazil", "gc_uca_km2_2025": 50.0, "ex_010_bus_2025": 20.0,
         "ex_010_nre_2025": 5.0, "ge_elv_avg_2025": 300.0, "tpa_names": "Parque A; Reserva B"}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["features_rows"] == 80


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/Brazil/stats")
    assert response.status_code == 200
    body = response.json()
    assert {"name", "count", "median", "mean", "missing_share"} <= set(body)
    assert body["name"] == "Brazil"
    assert body["count"] > 0


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/Atlantis/stats")
    assert response.status_code == 404


def test_top_limit(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top?limit=2")
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_predict_ok(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["above_median"], bool)
    assert 0 <= body["probability_above"] <= 1


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json={**VALID, "gc_uca_km2_2025": -5})
    assert response.status_code == 422


def test_predict_no_model(api_env, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 503