import math

import pytest
from fastapi.testclient import TestClient

from app import main


VALID_PAYLOAD = {
    "xt_pout_a_kw": 1.45,
    "bsp_soc_pct": 82.5,
    "temperature_c": 29.4,
    "cloud_cover_pct": 15.0,
    "wind_speed_kmh": 11.2,
    "solar_irradiance_wm2": 780.0,
    "hour": 12,
    "day_of_week": 2,
}


def test_health_endpoint_reports_loaded_model() -> None:
    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_expected_response_shape() -> None:
    with TestClient(main.app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "predicted_solar_power_kw",
        "target_column",
        "model_test_r2",
    }
    assert math.isfinite(body["predicted_solar_power_kw"])
    assert body["predicted_solar_power_kw"] >= 0.0
    assert body["target_column"] == "Solar power (ALL) [kW]"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bsp_soc_pct", 120.0),
        ("cloud_cover_pct", -1.0),
        ("wind_speed_kmh", -2.0),
        ("solar_irradiance_wm2", -10.0),
        ("hour", 24),
        ("day_of_week", 7),
    ],
)
def test_predict_rejects_out_of_range_inputs(field: str, value: float) -> None:
    payload = {**VALID_PAYLOAD, field: value}

    with TestClient(main.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_missing_required_feature() -> None:
    payload = {key: value for key, value in VALID_PAYLOAD.items() if key != "hour"}

    with TestClient(main.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_unexpected_feature() -> None:
    payload = {**VALID_PAYLOAD, "unrecognised_feature": 1}

    with TestClient(main.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_503_when_model_is_unavailable(monkeypatch) -> None:
    with TestClient(main.app) as client:
        monkeypatch.setattr(main, "artifact", None)
        response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
