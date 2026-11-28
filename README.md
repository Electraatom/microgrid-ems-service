# Microgrid Solar Forecaster Service

A containerized FastAPI microservice serving 15-minute microgrid solar power forecasts (`Solar power (ALL) [kW]`) from a serialized Scikit-learn `RandomForestRegressor` model trained on `final_training_dataset_15min.csv` (holdout Test MAE: `0.2594 kW`, Test R²: `0.6132`). Built alongside rural microgrid energy management forecasting and reinforcement learning control work.

## Project Structure

- `model/train_forecaster.py` — Chronological train/test split, Random Forest training, evaluation, and `.joblib` artifact export.
- `model/forecaster_model.joblib` — Serialized model bundle with feature ordering and evaluation metadata.
- `app/main.py` — FastAPI inference service with Pydantic schema validation, `GET /health`, and `POST /predict`.
- `tests/test_api.py` — Automated `pytest` tests for health checks, valid predictions, and input range validation.
- `Dockerfile` & `.dockerignore` — Container build definition for reproducible deployment on port `8000`.
- `.github/workflows/ci.yml` — GitHub Actions CI workflow running `pytest` and verifying the Docker build on `main`.

## Local Development

1. Create and activate `.venv`, then install dependencies from `requirements.txt`.
2. Run `python model/train_forecaster.py` to generate `model/forecaster_model.joblib`.
3. Run `uvicorn app.main:app --port 8000` and open `http://localhost:8000/docs`.

## Docker

- Build image: `docker build -t microgrid-forecaster:1.0 .`
- Run container: `docker run -d -p 8000:8000 --name microgrid-forecaster microgrid-forecaster:1.0`

## Tests

- Run suite: `PYTHONPATH=. pytest -v`
