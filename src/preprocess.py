"""Preprocess and merge raw Lahore weather and PM2.5 datasets into daily records.

Reproduces the exact cleaning and aggregation pipeline from
notebooks/01_pm25_training_and_evaluation.ipynb.
"""

import argparse
from pathlib import Path
import pandas as pd


def preprocess_datasets(weather_path: Path, pm25_path: Path, output_path: Path) -> pd.DataFrame:
    weather_df = pd.read_csv(weather_path)
    pm25_df = pd.read_csv(pm25_path)

    weather_df["time"] = pd.to_datetime(weather_df["time"])
    pm25_df["date"] = pd.to_datetime(pm25_df["date"])

    # Clean PM2.5: keep >= 18 reporting hours, drop missing and negative means
    pm25_clean = pm25_df[pm25_df["hours"] >= 18].copy()
    pm25_clean = pm25_clean.dropna(subset=["mean"])
    pm25_clean = pm25_clean[pm25_clean["mean"] >= 0].copy()
    pm25_clean = pm25_clean.rename(columns={"mean": "pm25"})

    # Aggregate hourly weather into daily features
    weather_df["date"] = weather_df["time"].dt.normalize()
    weather_daily = (
        weather_df.groupby("date")
        .agg(
            temperature_mean=("temperature_2m", "mean"),
            temperature_min=("temperature_2m", "min"),
            temperature_max=("temperature_2m", "max"),
            humidity_mean=("relative_humidity_2m", "mean"),
            precipitation_total=("precipitation", "sum"),
            wind_speed_mean=("wind_speed_10m", "mean"),
            wind_speed_max=("wind_speed_10m", "max"),
        )
        .reset_index()
    )

    # Inner merge on date and sort chronologically
    combined_df = pd.merge(
        weather_daily,
        pm25_clean,
        on="date",
        how="inner",
        validate="one_to_one",
    )
    combined_df = combined_df.sort_values("date").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_path, index=False)
    print(f"Saved {len(combined_df)} daily records to {output_path}")
    return combined_df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Preprocess Lahore weather and PM2.5 datasets.")
    parser.add_argument("--weather", type=Path, default=root / "data" / "raw" / "lahore_weather_2020_2025.csv")
    parser.add_argument("--pm25", type=Path, default=root / "data" / "raw" / "post-lahore.csv")
    parser.add_argument("--output", type=Path, default=root / "data" / "processed" / "lahore_combined_daily.csv")
    args = parser.parse_args()
    preprocess_datasets(args.weather, args.pm25, args.output)


if __name__ == "__main__":
    main()
