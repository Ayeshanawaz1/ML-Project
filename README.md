# Machine Learning-Based PM2.5 Prediction in Lahore Using Weather Factors

**Lahore Air Intelligence** is an end-to-end machine learning project and interactive Streamlit web application that estimates daily PM2.5 air pollution concentrations (µg/m³) in Lahore, Pakistan using meteorological and cyclical seasonal features.

- **Author:** Ayesha Nawaz Khan (BS Artificial Intelligence, 5th Semester)
- **Institution:** Department of Computer Science, Institute of Management Sciences (IMS), Peshawar, Pakistan
- **Course:** Machine Learning (Lab) — Final Term Project
- **Live Streamlit App:** https://ml-project-kvdjrgavtbujiu7c7xjahn.streamlit.app/

---

## 1. Project Introduction

Lahore consistently experiences severe seasonal air pollution, with winter smog episodes pushing daily PM2.5 concentrations well above 300–600 µg/m³. Because ground-level air quality monitoring is limited in coverage, understanding how meteorological conditions (temperature, relative humidity, precipitation, wind speed, and seasonality) relate to daily PM2.5 enables accessible, data-driven environmental estimation.

This project combines five years of historical Lahore weather and PM2.5 observations (`2020-01-01` to `2025-01-01`), compares four regression approaches using a leakage-free chronological train/test split, and deploys the best-performing Random Forest model in an interactive Streamlit dashboard.

---

## 2. Project Objectives

1. Collect, inspect, and clean historical hourly weather data and daily PM2.5 data for Lahore.
2. Aggregate hourly meteorological records into daily features and merge them with validated daily PM2.5 observations.
3. Perform exploratory data analysis (distribution, correlations, time-series trends, and monthly seasonality).
4. Engineer cyclical seasonal features (`month_sin`, `month_cos`) to represent yearly periodicity.
5. Implement and compare four regression models: Baseline (`DummyRegressor`), Linear Regression, Decision Tree Regressor, and Random Forest Regressor.
6. Evaluate models on an unseen chronological test split using MAE, RMSE, and R², and analyze feature importance and residuals.
7. Integrate the best-performing model into an interactive **Streamlit** dashboard for estimation, trend exploration, and model insights.

---

## 3. Dataset Information

| Dataset | Path | Records | Date Range | Description |
| :--- | :--- | ---: | :--- | :--- |
| Raw Weather | `data/raw/lahore_weather_2020_2025.csv` | 43,872 hourly rows | `2020-01-01` to `2025-01-01` | Hourly temperature, humidity, precipitation, wind speed, and weather codes |
| Raw PM2.5 | `data/raw/post-lahore.csv` | 1,981 daily rows | `2019-05-09` to `2025-02-18` | Daily derived PM2.5 mean, max hourly value, and reporting hours |
| Combined Daily | `data/processed/lahore_combined_daily.csv` | 1,640 daily rows | `2020-01-01` to `2025-01-01` | Cleaned (`hours >= 18`, non-null, `pm25 >= 0`) inner-merged daily dataset |

- **Chronological Split (80% / 20%, no shuffling):**
  - **Training set:** 1,312 days (`2020-01-01` to `2023-12-12`)
  - **Testing set:** 328 days (`2023-12-13` to `2025-01-01`)
- **Input Features (6):** `temperature_mean`, `humidity_mean`, `precipitation_total`, `wind_speed_mean`, `month_sin`, `month_cos`
- **Target Variable:** `pm25` (daily mean PM2.5 in µg/m³; mean `121.58`, max `629.75`)

See [data_dictionary.md](data_dictionary.md) for complete column definitions and derived feature formulas.

---

## 4. Model Performance Summary

Evaluated on the chronological test set (328 unseen days, `2023-12-13` to `2025-01-01`):

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² Score |
| :--- | ---: | ---: | ---: |
| Baseline (`DummyRegressor`, mean) | 88.270 | 122.030 | -0.106 |
| Linear Regression (`StandardScaler` + OLS) | 53.681 | 80.138 | 0.523 |
| Decision Tree Regressor (`random_state=42`) | 52.633 | 80.793 | 0.515 |
| **Random Forest Regressor (`n_estimators=300`, `random_state=42`)** | **43.767** | **71.556** | **0.620** |

Full experiment details are documented in [experiment_log.csv](experiment_log.csv).

---

## 5. Technologies Used

- **Language:** Python 3.12
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn==1.6.1`, `joblib`
- **Visualization:** `plotly`, `matplotlib`, `seaborn`
- **Web Dashboard:** `streamlit`
- **Experimentation Environment:** Google Colab & Jupyter Notebooks

---

## 6. Project Structure

```text
ML-Project/
├── README.md                                 # Project documentation & usage guide
├── requirements.txt                          # Python dependencies
├── data_dictionary.md                        # Raw, processed & engineered feature definitions
├── experiment_log.csv                        # Logged model experiments & test metrics
├── .gitignore                                # Ignored files & secret-safety rules
├── dashboard/
│   └── app.py                                # 5-page Streamlit dashboard (Lahore Air Intelligence)
├── evidence/                                 # Original unedited screenshots & Evidence PDF
├── data/
│   ├── raw/
│   │   ├── lahore_weather_2020_2025.csv      # Raw hourly weather dataset
│   │   └── post-lahore.csv                   # Raw daily PM2.5 dataset
│   └── processed/
│       └── lahore_combined_daily.csv         # Cleaned & merged daily dataset (1,640 rows)
├── models/
│   ├── random_forest_pm25.pkl                # Saved final Random Forest model (300 trees)
│   └── feature_columns.json                  # Ordered feature schema for inference
├── notebooks/
│   ├── 01_pm25_training_and_evaluation.ipynb # Full EDA, training, evaluation & residual analysis
│   └── 02_dashboard_development.ipynb        # Streamlit dashboard construction notebook
├── results/
│   ├── figures/
│   │   ├── actual_vs_predicted.png           # Random Forest actual vs predicted test plot
│   │   └── monthly_pm25.png                  # Monthly average PM2.5 seasonal bar chart
│   └── metrics/
│       └── model_comparison.csv              # Model evaluation summary table
└── src/
    ├── __init__.py
    ├── preprocess.py                         # Raw-to-processed data cleaning & merging pipeline
    ├── train.py                              # Reproducible model training & evaluation CLI
    └── predict.py                            # Command-line PM2.5 estimation script
```

---

## 7. Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Ayeshanawaz1/ML-Project.git
   cd ML-Project
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. How to Run the Project

### A. Quick Mode (Fast Verification)
To verify the end-to-end training and evaluation pipeline quickly without waiting for all 300 Random Forest trees (runs in a few seconds with `n_estimators=50` and does not overwrite the saved final model unless `--save` is passed):
```bash
python src/train.py --quick
```

To run a quick single-day CLI prediction using the saved model:
```bash
python src/predict.py --date 2025-01-02 --temperature 12.0 --humidity 85.0 --precipitation 0.0 --wind-speed 5.5
```

### B. Full Data Preprocessing & Model Training (Recreate Saved Model)
1. *(Optional)* Rebuild `data/processed/lahore_combined_daily.csv` from the raw datasets:
   ```bash
   python src/preprocess.py
   ```
2. Train all four models (`Baseline`, `Linear Regression`, `Decision Tree`, `Random Forest` with `n_estimators=300, random_state=42`) and save the final model (`models/random_forest_pm25.pkl`), feature schema (`models/feature_columns.json`), and metrics (`results/metrics/model_comparison.csv`):
   ```bash
   python src/train.py --save
   ```

### C. Run the Streamlit Dashboard
Launch the interactive **Lahore Air Intelligence** dashboard locally:
```bash
streamlit run dashboard/app.py
```
Then open the local URL printed in the terminal (default: `http://localhost:8501`).

---

## 9. Important Limitations

- This system estimates **same-day** PM2.5 concentrations from weather and calendar month inputs; it is not a next-day forecasting system.
- PM2.5 values in `post-lahore.csv` are labeled `derived`, and weather alone does not capture all emission sources (traffic, industrial activity, crop residue burning).
- Predictions are academic model estimates and should not replace official environmental monitoring readings.
