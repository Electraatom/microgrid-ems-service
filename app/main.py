from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "forecaster_model.joblib"

artifact: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained model once when the API process starts."""
    global artifact

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. "
            "See the README for model setup instructions."
        )

    loaded_artifact = joblib.load(MODEL_PATH)
    required_keys = {"model", "feature_cols", "target_col"}
    missing_keys = required_keys.difference(loaded_artifact)

    if missing_keys:
        raise RuntimeError(
            "Model artifact is missing required metadata: "
            + ", ".join(sorted(missing_keys))
        )

    artifact = loaded_artifact
    try:
        yield
    finally:
        artifact = None


app = FastAPI(
    title="Microgrid Solar Forecaster API",
    version="1.1.0",
    description=(
        "Inference service for microgrid solar power predictions at 15-minute data resolution. "
        "The API serves a pre-trained scikit-learn Random Forest model."
    ),
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    xt_pout_a_kw: float = Field(
        ..., description="Inverter output power XT-Pout a [kW]"
    )
    bsp_soc_pct: float = Field(
        ..., ge=0.0, le=100.0, description="Battery state of charge [%]"
    )
    temperature_c: float = Field(..., description="Ambient temperature [C]")
    cloud_cover_pct: float = Field(
        ..., ge=0.0, le=100.0, description="Cloud cover [%]"
    )
    wind_speed_kmh: float = Field(
        ..., ge=0.0, description="Wind speed [km/h]"
    )
    solar_irradiance_wm2: float = Field(
        ..., ge=0.0, description="Solar irradiance [W/m2]"
    )
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(
        ..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)"
    )


class ForecastResponse(BaseModel):
    predicted_solar_power_kw: float
    target_column: str
    model_test_r2: float | None = None


@app.get("/health", tags=["Operations"])
def health() -> dict[str, str | bool]:
    """Report process health and whether the model is loaded."""
    return {
        "status": "ok",
        "model_loaded": artifact is not None,
    }


@app.post("/predict", response_model=ForecastResponse, tags=["Forecast"])
def predict(payload: ForecastRequest) -> ForecastResponse:
    """Return a solar power prediction for one 15-minute input record."""
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact is not loaded.",
        )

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

    try:
        feature_cols = artifact["feature_cols"]
        input_frame = pd.DataFrame([row]).reindex(columns=feature_cols)
        if input_frame.isna().any().any():
            raise ValueError("The model feature metadata does not match the API input.")

        prediction = float(artifact["model"].predict(input_frame)[0])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="The model could not produce a prediction.",
        ) from exc

    return ForecastResponse(
        predicted_solar_power_kw=round(max(0.0, prediction), 4),
        target_column=artifact["target_col"],
        model_test_r2=artifact.get("test_r2"),
    )
