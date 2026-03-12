from __future__ import annotations

import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.pipeline.config import DB_PATH, MODELS_DIR


def _build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy().sort_values("ts_hour")
    df["ts_hour"] = pd.to_datetime(df["ts_hour"])
    df["hour"] = df["ts_hour"].dt.hour
    df["day_of_week"] = df["ts_hour"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    for lag in [1, 2, 3, 24, 48]:
        df[f"lag_{lag}"] = df["occupancy_count"].shift(lag)

    df["rolling_6h"] = df["occupancy_count"].rolling(6).mean()
    df["rolling_24h"] = df["occupancy_count"].rolling(24).mean()

    return df.dropna().reset_index(drop=True)


def train_models() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH))
    hourly = con.execute("select ts_hour, occupancy_count from mart_hourly_occupancy order by ts_hour").fetchdf()
    con.close()

    dataset = _build_features(hourly)
    feature_cols = [c for c in dataset.columns if c not in ["ts_hour", "occupancy_count"]]

    split_idx = int(len(dataset) * 0.8)
    train_df = dataset.iloc[:split_idx]
    test_df = dataset.iloc[split_idx:]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_cols], train_df["occupancy_count"])

    preds = model.predict(test_df[feature_cols])
    mae = float(mean_absolute_error(test_df["occupancy_count"], preds))

    detector = IsolationForest(contamination=0.03, random_state=42)
    detector.fit(dataset[feature_cols + ["occupancy_count"]])

    joblib.dump(model, MODELS_DIR / "occupancy_forecast.joblib")
    joblib.dump(detector, MODELS_DIR / "occupancy_anomaly.joblib")

    metadata = {
        "feature_cols": feature_cols,
        "mae": mae,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
    }
    (MODELS_DIR / "forecast_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def forecast_next_24h() -> pd.DataFrame:
    model = joblib.load(MODELS_DIR / "occupancy_forecast.joblib")
    detector = joblib.load(MODELS_DIR / "occupancy_anomaly.joblib")
    metadata = json.loads((MODELS_DIR / "forecast_metadata.json").read_text())
    feature_cols = metadata["feature_cols"]

    con = duckdb.connect(str(DB_PATH))
    history = con.execute("select ts_hour, occupancy_count from mart_hourly_occupancy order by ts_hour").fetchdf()
    con.close()

    history["ts_hour"] = pd.to_datetime(history["ts_hour"])

    outputs = []
    full = history.copy()
    full["ts_hour"] = pd.to_datetime(full["ts_hour"])

    for step in range(24):
        next_hour = full["ts_hour"].max() + pd.Timedelta(hours=1)

        new_row = pd.DataFrame({"ts_hour": [next_hour], "occupancy_count": [np.nan]})
        temp = pd.concat([full, new_row], ignore_index=True)
        # Always ensure datetime dtype is preserved after concat
        temp["ts_hour"] = pd.to_datetime(temp["ts_hour"])

        temp["hour"] = temp["ts_hour"].dt.hour
        temp["day_of_week"] = temp["ts_hour"].dt.dayofweek
        temp["is_weekend"] = (temp["day_of_week"] >= 5).astype(int)

        for lag in [1, 2, 3, 24, 48]:
            temp[f"lag_{lag}"] = temp["occupancy_count"].shift(lag)

        temp["rolling_6h"] = temp["occupancy_count"].rolling(6).mean()
        temp["rolling_24h"] = temp["occupancy_count"].rolling(24).mean()

        row = temp.iloc[[-1]].copy()
        for col in feature_cols:
            if pd.isna(row[col]).any():
                row[col] = 0

        pred = float(model.predict(row[feature_cols])[0])

        anomaly_flag = int(
            detector.predict(
                pd.DataFrame(
                    {**{c: row.iloc[0][c] for c in feature_cols}, "occupancy_count": pred},
                    index=[0],
                )
            )[0] == -1
        )

        outputs.append(
            {
                "ts_hour": next_hour,
                "forecast_occupancy": round(max(0, pred), 2),
                "anomaly_risk": anomaly_flag,
            }
        )

        appended = pd.DataFrame({"ts_hour": [next_hour], "occupancy_count": [pred]})
        full = pd.concat([full, appended], ignore_index=True)
        full["ts_hour"] = pd.to_datetime(full["ts_hour"])

    return pd.DataFrame(outputs)


if __name__ == "__main__":
    meta = train_models()
    print(f"Training completed. MAE={meta['mae']:.3f}")
    print(forecast_next_24h().head())
