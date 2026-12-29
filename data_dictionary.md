# Data Dictionary

This document describes all columns in the raw datasets, the merged daily dataset, and the derived features used for modeling in **Machine Learning-Based PM2.5 Prediction in Lahore Using Weather Factors**.

---

## 1. Raw Weather Dataset (`data/raw/lahore_weather_2020_2025.csv`)

- **Granularity:** Hourly meteorological observations for Lahore, Pakistan
- **Date Range:** `2020-01-01 00:00:00` to `2025-01-01 23:00:00`
- **Rows:** 43,872 | **Columns:** 12

| Column | Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `time` | datetime (string) | `YYYY-MM-DD HH:MM:SS` | Hourly timestamp of weather observation |
| `temperature_2m` | float64 | °C | Air temperature measured at 2 meters above ground |
| `relative_humidity_2m` | int64 | % (0–100) | Relative humidity measured at 2 meters above ground |
| `precipitation` | float64 | mm | Hourly total precipitation |
| `wind_speed_10m` | float64 | km/h | Wind speed measured at 10 meters above ground |
| `weathercode` | int64 | WMO code | Numeric weather condition code |
| `Year` | int64 | 2020–2025 | Calendar year of observation |
| `month` | int64 | 1–12 | Calendar month of observation |
| `Day` | int64 | 1–31 | Day of month |
| `hour` | int64 | 0–23 | Hour of day |
| `season` | string | e.g., `winters`, `summers` | Categorical season label |
| `weather_Description` | string | Text (2,443 missing) | Human-readable weather condition description (e.g., `Overcast`) |

---

## 2. Raw PM2.5 Dataset (`data/raw/post-lahore.csv`)

- **Granularity:** Daily air quality records for Lahore, Pakistan
- **Date Range:** `2019-05-09` to `2025-02-18`
- **Rows:** 1,981 | **Columns:** 5

| Column | Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `date` | date (string) | `YYYY-MM-DD` | Calendar date of daily PM2.5 summary |
| `mean` | float64 | µg/m³ | Daily mean PM2.5 concentration (58 missing, 2 negative values removed during cleaning) |
| `max_hour` | float64 | µg/m³ | Maximum hourly PM2.5 recorded on that date |
| `hours` | int64 | 1–24 | Number of hourly PM2.5 observations available for that day (filtered to `>= 18`) |
| `status` | string | `derived` | Data source/processing status indicator (all 1,981 records labeled `derived`) |

---

## 3. Processed Combined Daily Dataset (`data/processed/lahore_combined_daily.csv`)

Created by aggregating `lahore_weather_2020_2025.csv` to daily statistics (1,828 days), filtering `post-lahore.csv` to `hours >= 18`, non-null, and `mean >= 0` (1,921 days), and performing a chronologically sorted inner join on `date`.

- **Date Range:** `2020-01-01` to `2025-01-01`
- **Rows:** 1,640 | **Columns:** 12 | **Missing Values:** 0 | **Duplicate Dates:** 0

| Column | Type | Unit | Role | Description |
| :--- | :--- | :--- | :--- | :--- |
| `date` | date | `YYYY-MM-DD` | Index / Key | Calendar date (chronologically sorted) |
| `temperature_mean` | float64 | °C | **Model Feature** | Daily mean of `temperature_2m` |
| `temperature_min` | float64 | °C | Reference | Daily minimum of `temperature_2m` |
| `temperature_max` | float64 | °C | Reference | Daily maximum of `temperature_2m` |
| `humidity_mean` | float64 | % | **Model Feature** | Daily mean of `relative_humidity_2m` |
| `precipitation_total` | float64 | mm | **Model Feature** | Daily sum of `precipitation` |
| `wind_speed_mean` | float64 | km/h | **Model Feature** | Daily mean of `wind_speed_10m` |
| `wind_speed_max` | float64 | km/h | Reference | Daily maximum of `wind_speed_10m` |
| `pm25` | float64 | µg/m³ | **Target Variable** | Daily mean PM2.5 concentration (renamed from `mean`; range: `7.67`–`629.75`, mean: `121.58`) |
| `max_hour` | float64 | µg/m³ | Metadata | Peak hourly PM2.5 concentration for that day |
| `hours` | int64 | count (18–24) | Metadata | Number of hourly PM2.5 measurements used in the daily mean |
| `status` | string | `derived` | Metadata | PM2.5 record status flag |

---

## 4. Derived Features Engineered for Modeling

Computed during training (`notebooks/01_pm25_training_and_evaluation.ipynb`, `src/train.py`) and inference (`dashboard/app.py`, `src/predict.py`):

| Feature | Formula | Range | Purpose |
| :--- | :--- | :--- | :--- |
| `month` | `date.dt.month` | `1` to `12` | Calendar month extracted from `date` (intermediate feature) |
| `month_sin` | $\sin(2\pi \cdot \text{month} / 12)$ | `-1.0` to `1.0` | **Model Feature** — Cyclical sine encoding preserving December–January continuity |
| `month_cos` | $\cos(2\pi \cdot \text{month} / 12)$ | `-1.0` to `1.0` | **Model Feature** — Cyclical cosine encoding capturing winter smog vs. monsoon seasonality |

### Final Model Feature Vector (`models/feature_columns.json`)
```json
[
    "temperature_mean",
    "humidity_mean",
    "precipitation_total",
    "wind_speed_mean",
    "month_sin",
    "month_cos"
]
```
