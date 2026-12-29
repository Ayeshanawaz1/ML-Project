"""Train and evaluate PM2.5 regression models on chronological Lahore daily data.

Reproduces the exact modeling pipeline from notebooks/01_pm25_training_and_evaluation.ipynb.
Use `--quick` for a fast verification run (50 Random Forest trees, no overwrite).
Use `--save` to write the trained model, feature schema, and metrics to disk.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


FEATURE_COLUMNS = [
    "temperature_mean",
    "humidity_mean",
    "precipitation_total",
    "wind_speed_mean",
    "month_sin",
    "month_cos",
]


def load_features(data_path: Path):
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["month"] = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df, df[FEATURE_COLUMNS], df["pm25"]


def train_and_evaluate(data_path: Path, quick: bool = False, save: bool = False, root: Path = Path(".")):
    df, X, y = load_features(data_path)

    split_index = int(len(X) * 0.80)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    n_estimators = 50 if quick else 300
    print(f"Mode: {'QUICK' if quick else 'FULL'} | Train: {len(X_train)} | Test: {len(X_test)} | RF trees: {n_estimators}")

    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1),
    }

    rows = []
    fitted = {}
    for name, est in models.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, preds),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
                "R2": r2_score(y_test, preds),
            }
        )
        fitted[name] = est

    comparison_df = pd.DataFrame(rows)
    print("\nModel Comparison (Chronological Test Set):")
    print(comparison_df.round(3).to_string(index=False))

    if save:
        models_dir = root / "models"
        metrics_dir = root / "results" / "metrics"
        models_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(fitted["Random Forest"], models_dir / "random_forest_pm25.pkl")
        with open(models_dir / "feature_columns.json", "w", encoding="utf-8") as f:
            json.dump(FEATURE_COLUMNS, f, indent=4)
        comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
        print(f"\nSaved model artifacts to {models_dir} and metrics to {metrics_dir}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train and evaluate Lahore PM2.5 regression models.")
    parser.add_argument("--data", type=Path, default=root / "data" / "processed" / "lahore_combined_daily.csv")
    parser.add_argument("--quick", action="store_true", help="Fast verification mode (50 RF trees).")
    parser.add_argument("--save", action="store_true", help="Save trained Random Forest model and metrics.")
    args = parser.parse_args()
    train_and_evaluate(args.data, quick=args.quick, save=args.save, root=root)


if __name__ == "__main__":
    main()
