import joblib
import pandas as pd
import pytest

from model import train_forecaster


def make_training_frame(rows: int = 20) -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01", periods=rows, freq="15min")
    frame = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "XT-Pout a [kW]": [0.5 + index * 0.1 for index in range(rows)],
            "BSP-SOC [%]": [60 + index % 20 for index in range(rows)],
            "Temperature [C]": [25 + index % 8 for index in range(rows)],
            "Cloud_Cover [%]": [index % 100 for index in range(rows)],
            "Wind_Speed [km/h]": [2 + index % 10 for index in range(rows)],
            "Solar_Irradiance [W/m2]": [100 + index * 20 for index in range(rows)],
            "Solar power (ALL) [kW]": [0.2 + index * 0.15 for index in range(rows)],
        }
    )
    return frame


def test_training_script_saves_model_artifact(tmp_path, monkeypatch) -> None:
    data_path = tmp_path / "training.csv"
    artifact_path = tmp_path / "model" / "forecaster_model.joblib"
    frame = make_training_frame()
    frame.loc[2, "Temperature [C]"] = "invalid"
    frame.loc[4, "Solar power (ALL) [kW]"] = float("inf")
    frame.to_csv(data_path, index=False)

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_forecaster.py",
            "--data",
            str(data_path),
            "--output",
            str(artifact_path),
        ],
    )

    train_forecaster.main()

    assert artifact_path.is_file()
    artifact = joblib.load(artifact_path)
    assert artifact["target_col"] == train_forecaster.TARGET_COL
    assert artifact["feature_cols"] == train_forecaster.FEATURE_COLS
    assert artifact["test_mae_kw"] >= 0
    assert isinstance(artifact["test_r2"], float)


def test_training_script_rejects_too_few_valid_rows(tmp_path, monkeypatch) -> None:
    data_path = tmp_path / "small.csv"
    make_training_frame(rows=5).to_csv(data_path, index=False)
    artifact_path = tmp_path / "model.joblib"

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_forecaster.py",
            "--data",
            str(data_path),
            "--output",
            str(artifact_path),
        ],
    )

    with pytest.raises(ValueError, match="At least six valid"):
        train_forecaster.main()

    assert not artifact_path.exists()
