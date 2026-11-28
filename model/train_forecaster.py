from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "final_training_dataset_15min.csv"
ARTIFACT_PATH = Path(__file__).resolve().parent / "forecaster_model.joblib"

FEATURE_COLS = [
    "XT-Pout a [kW]",
    "BSP-SOC [%]",
    "Temperature [C]",
    "Cloud_Cover [%]",
    "Wind_Speed [km/h]",
    "Solar_Irradiance [W/m2]",
    "hour",
    "day_of_week",
]
TARGET_COL = "Solar power (ALL) [kW]"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["hour"] = df["Timestamp"].dt.hour
    df["day_of_week"] = df["Timestamp"].dt.dayofweek

    clean_df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    X = clean_df[FEATURE_COLS]
    y = clean_df[TARGET_COL]

    # Chronological split (no shuffle) avoids time-series leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=14,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "test_mae_kw": round(float(mae), 4),
        "test_r2": round(float(r2), 4),
    }
    joblib.dump(artifact, ARTIFACT_PATH)
    print(f"Saved model to {ARTIFACT_PATH} | Test MAE: {mae:.4f} kW | Test R2: {r2:.4f}")


if __name__ == "__main__":
    main()
