from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_valid_payload() -> None:
    payload = {
        "xt_pout_a_kw": 1.45,
        "bsp_soc_pct": 82.5,
        "temperature_c": 29.4,
        "cloud_cover_pct": 15.0,
        "wind_speed_kmh": 11.2,
        "solar_irradiance_wm2": 780.0,
        "hour": 12,
        "day_of_week": 2,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_solar_power_kw"] >= 0.0
        assert data["target_column"] == "Solar power (ALL) [kW]"


def test_predict_rejects_invalid_soc() -> None:
    bad_payload = {
        "xt_pout_a_kw": 1.45,
        "bsp_soc_pct": 120.0,
        "temperature_c": 29.4,
        "cloud_cover_pct": 15.0,
        "wind_speed_kmh": 11.2,
        "solar_irradiance_wm2": 780.0,
        "hour": 12,
        "day_of_week": 2,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)
        assert response.status_code == 422
