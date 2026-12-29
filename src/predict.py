"""CLI inference script for estimating daily PM2.5 in Lahore using the saved Random Forest model."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict_pm25(
    date_str: str,
    temperature: float,
    humidity: float,
    precipitation: float,
    wind_speed: float,
    model_path: Path,
    features_path: Path,
) -> float:
    month = datetime.strptime(date_str, "%Y-%m-%d").month
    month_sin = float(np.sin(2 * np.pi * month / 12))
    month_cos = float(np.cos(2 * np.pi * month / 12))

    with open(features_path, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    row = pd.DataFrame(
        [
            {
                "temperature_mean": temperature,
                "humidity_mean": humidity,
                "precipitation_total": precipitation,
                "wind_speed_mean": wind_speed,
                "month_sin": month_sin,
                "month_cos": month_cos,
            }
        ]
    )[feature_columns]

    model = joblib.load(model_path)
    return float(model.predict(row)[0])


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Estimate daily PM2.5 in Lahore from weather inputs.")
    parser.add_argument("--date", required=True, help="Date in YYYY-MM-DD format (e.g., 2025-01-02)")
    parser.add_argument("--temperature", type=float, required=True, help="Daily mean temperature (°C)")
    parser.add_argument("--humidity", type=float, required=True, help="Daily mean relative humidity (%)")
    parser.add_argument("--precipitation", type=float, default=0.0, help="Daily total precipitation (mm)")
    parser.add_argument("--wind-speed", type=float, required=True, help="Daily mean wind speed (km/h)")
    parser.add_argument("--model", type=Path, default=root / "models" / "random_forest_pm25.pkl")
    parser.add_argument("--features", type=Path, default=root / "models" / "feature_columns.json")
    args = parser.parse_args()

    estimate = predict_pm25(
        args.date,
        args.temperature,
        args.humidity,
        args.precipitation,
        args.wind_speed,
        args.model,
        args.features,
    )
    print(f"Estimated daily PM2.5 for {args.date}: {estimate:.2f} µg/m³")


if __name__ == "__main__":
    main()
