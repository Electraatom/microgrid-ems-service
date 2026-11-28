# Microgrid Solar Forecaster Service

A containerised FastAPI inference service that predicts solar power from one row of microgrid measurements at 15-minute data resolution. The current model predicts the target associated with the supplied row; it is not yet a validated future-horizon forecasting model.

The service loads a pre-trained scikit-learn `RandomForestRegressor` and exposes a validated HTTP API. It demonstrates the software-engineering path from a trained ML model to a reproducible, testable service: API design, model packaging, Docker, automated tests and GitHub Actions.

> **Scope:** This repository contains a solar-power prediction component only. It is not the complete microgrid energy-management system, does not dispatch generators or batteries, does not establish a future prediction horizon, and does not represent a field-deployed controller.

## Results at a glance

| Item | Value |
|---|---|
| Prediction target | `Solar power (ALL) [kW]` |
| Data resolution | 15 minutes |
| Estimator | scikit-learn Random Forest Regressor |
| Holdout MAE | 0.2594 kW |
| Holdout R² | 0.6132 |
| API | FastAPI |
| Container | Docker |
| Automated tests | pytest |
| CI | GitHub Actions |

The reported metrics are recorded in the committed model artifact from its chronological holdout evaluation. The source dataset is not included, so this repository's CI cannot independently retrain the model or reproduce those figures. They are dataset- and split-specific, not a guarantee of performance on unseen sites or future operating conditions.

## Architecture

```mermaid
flowchart LR
    A[Training dataset] --> B[train_forecaster.py]
    B --> C[Chronological train/test split]
    C --> D[RandomForestRegressor]
    D --> E[forecaster_model.joblib]
    E --> F[FastAPI application]
    G[HTTP client] --> H[POST /predict]
    H --> F
    F --> I[Pydantic validation]
    I --> J[Feature ordering]
    J --> K[Model inference]
    K --> L[JSON forecast response]
    F --> M[GET /health]
```

## Repository structure

```text
.
├── app/
│   └── main.py                 # FastAPI application and inference endpoints
├── model/
│   ├── train_forecaster.py     # Training and evaluation script
│   └── forecaster_model.joblib # Serialized estimator and feature metadata
├── tests/
│   └── test_api.py             # API and input-validation tests
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions test and Docker build
├── .dockerignore
├── .gitignore
├── Dockerfile
└── requirements.txt
```

## Run locally

### Requirements

- Python 3.11
- pip
- Git

### Install dependencies

```bash
git clone https://github.com/Electraatom/microgrid-ems-service.git
cd microgrid-ems-service

python3.11 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Start the API

The pre-trained model artifact must be present at `model/forecaster_model.joblib`.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Interactive API documentation: http://localhost:8000/docs
- Health endpoint: http://localhost:8000/health

### Example request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "xt_pout_a_kw": 1.45,
    "bsp_soc_pct": 82.5,
    "temperature_c": 29.4,
    "cloud_cover_pct": 15.0,
    "wind_speed_kmh": 11.2,
    "solar_irradiance_wm2": 780.0,
    "hour": 12,
    "day_of_week": 2
  }'
```

The response contains the predicted solar power in kW, the target column and the model's recorded holdout R².

## Run tests

```bash
PYTHONPATH=. pytest -v
```

The tests cover successful model startup, health reporting, prediction response structure, invalid ranges, missing or unexpected input fields, and unavailable-model handling.

## Build and run with Docker

The Docker image includes the pinned Python dependencies, API source and serialized model artifact.

```bash
docker build -t microgrid-forecaster:local .
docker run --rm -p 8000:8000 microgrid-forecaster:local
```

Then open http://localhost:8000/docs.

## Train the model

By default, the training script looks for the source dataset at the repository's parent directory:

```text
<parent-directory>/
├── final_training_dataset_15min.csv
└── microgrid-ems-service/
    └── model/
        └── train_forecaster.py
```

Run training from the repository root with the default dataset location:

```bash
python model/train_forecaster.py
```

Or provide an explicit dataset and output path:

```bash
python model/train_forecaster.py \
  --data /path/to/final_training_dataset_15min.csv \
  --output model/forecaster_model.joblib
```

The script validates required columns, parses and sorts records by timestamp, removes incomplete rows, then performs a chronological 80/20 train/test split without shuffling. It trains the Random Forest model, evaluates MAE and R², and writes the model bundle to the requested output path.

**Data availability:** The source CSV is not included in this repository. Obtain and place the dataset at the path above before retraining. The committed model bundle allows inference without the training dataset.

## Model and API notes

- The model bundle stores the fitted estimator, ordered feature names, target name and holdout metrics.
- The API validates the eight named input features and rejects out-of-range SOC, cloud cover, wind speed, irradiance, hour and weekday values.
- Model predictions are clamped to zero because negative solar generation is not meaningful for this target.
- The service loads the model once during application startup. A missing or incompatible artifact prevents the application from starting.
- The service expects one input record per request; it is not currently a batch or streaming API.
- The training script pairs each row's features with that row's target and does not shift the target forward. Therefore, the 15-minute figure describes the dataset resolution, not a verified 15-minute-ahead forecast horizon. A future-horizon claim requires an explicitly shifted target and time-aware validation.

## Reproducibility and limitations

- The training CSV is external to this repository and is not versioned here.
- The reported test metrics reflect one chronological holdout split. Seasonal, site-level and out-of-distribution validation are not claimed.
- The model artifact is approximately 50.58 MB. It is currently stored directly in Git; this is below GitHub's 100 MB per-file hard limit but above the 50 MB warning threshold. A release asset or Git LFS can be considered if the artifact grows or frequent model versions are added.
- The API is an inference demonstration and should not be connected to safety-critical control without additional validation, monitoring, operational safeguards and field testing.

## Continuous integration

GitHub Actions runs the pytest suite and builds the Docker image on pushes and pull requests targeting `main`. See the [Actions tab](https://github.com/Electraatom/microgrid-ems-service/actions) for the latest run status.

## Technology stack

Python 3.11 · FastAPI · Pydantic · scikit-learn · pandas · NumPy · joblib · pytest · Docker · GitHub Actions
