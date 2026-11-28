import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "final_training_dataset_15min.csv"
)
DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "forecaster_model.joblib"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the microgrid 15-minute solar power forecaster."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the source CSV dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_PATH,
        help="Path where the trained joblib artifact will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {args.data}. "
            "Pass its location with --data."
        )

    df = pd.read_csv(args.data)
    required_columns = {"Timestamp", *FEATURE_COLS[:6], TARGET_COL}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    # Sort by time before splitting; input CSV row order is not assumed.
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").copy()
    df["hour"] = df["Timestamp"].dt.hour
    df["day_of_week"] = df["Timestamp"].dt.dayofweek

    # Convert model inputs and target to numeric values; discard invalid rows.
    numeric_cols = FEATURE_COLS + [TARGET_COL]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df[numeric_cols] = df[numeric_cols].replace([float("inf"), float("-inf")], float("nan"))
    clean_df = df[numeric_cols].dropna()
    if len(clean_df) < 6:
        raise ValueError(
            "At least six valid timestamped records are required "
            "to leave at least two records in the holdout set for R² evaluation."
        )

    X = clean_df[FEATURE_COLS]
    y = clean_df[TARGET_COL]

    # Preserve temporal order to avoid random-shuffle leakage.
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

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "test_mae_kw": round(float(mae), 4),
        "test_r2": round(float(r2), 4),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output)
    print(
        f"Saved model to {args.output} | "
        f"Test MAE: {mae:.4f} kW | Test R2: {r2:.4f}"
    )


if __name__ == "__main__":
    main()
