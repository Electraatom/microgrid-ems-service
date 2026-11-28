from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "forecaster_model.joblib"

app = FastAPI(
    title="Microgrid Solar Forecaster API",
    version="1.0.0",
    description="Inference microservice predicting 15-minute microgrid solar power output (kW).",
)

artifact = None


class ForecastRequest(BaseModel):
    xt_pout_a_kw: float = Field(..., description="Inverter output power XT-Pout a [kW]")
    bsp_soc_pct: float = Field(..., ge=0.0, le=100.0, description="Battery SOC BSP-SOC [%]")
    temperature_c: float = Field(..., description="Ambient temperature [C]")
    cloud_cover_pct: float = Field(..., ge=0.0, le=100.0, description="Cloud cover [%]")
    wind_speed_kmh: float = Field(..., ge=0.0, description="Wind speed [km/h]")
    solar_irradiance_wm2: float = Field(..., ge=0.0, description="Solar irradiance [W/m2]")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")


class ForecastResponse(BaseModel):
    predicted_solar_power_kw: float
    target_column: str
    model_test_r2: float | None = None


@app.on_event("startup")
def load_model() -> None:
    global artifact
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": artifact is not None,
    }


@app.post("/predict", response_model=ForecastResponse)
def predict(payload: ForecastRequest) -> ForecastResponse:
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    row = {
        "XT-Pout a [kW]": payload.xt_pout_a_kw,
        "BSP-SOC [%]": payload.bsp_soc_pct,
        "Temperature [C]": payload.temperature_c,
        "Cloud_Cover [%]": payload.cloud_cover_pct,
        "Wind_Speed [km/h]": payload.wind_speed_kmh,
        "Solar_Irradiance [W/m2]": payload.solar_irradiance_wm2,
        "hour": payload.hour,
        "day_of_week": payload.day_of_week,
    }

    feature_cols = artifact["feature_cols"]
    X_input = pd.DataFrame([row])[feature_cols]
    pred_kw = float(artifact["model"].predict(X_input)[0])

    return ForecastResponse(
        predicted_solar_power_kw=round(max(0.0, pred_kw), 4),
        target_column=artifact["target_col"],
        model_test_r2=artifact.get("test_r2"),
    )
