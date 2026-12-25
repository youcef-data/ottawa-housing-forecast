# Ottawa Housing Price Forecasting Pipeline / Pipeline de prévision immobilière (Ottawa)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## English

An **end-to-end data engineering, econometrics, and machine learning pipeline** that cleans messy Ottawa housing listings, engineers hedonic pricing features, benchmarks 3 regression models (`Ridge`, `RandomForest`, `GradientBoosting`), generates diagnostic charts, and predicts prices with a 90% interval.

### Pipeline Stages
1. **Data Cleaning & Audit (`src/cleaning.py`)** — Parses currency strings (`"$650,000"`), canonicalizes neighborhood names (*Orléans*, *The Glebe*, *Westboro*, etc.), removes duplicates & impossible outliers, imputes missing values via property-type medians, and outputs a full audit report.
2. **Feature Engineering (`src/features.py`)** — Computes `property_age`, cyclical seasonality (`month_sin`/`month_cos`), `sqft_per_bedroom`, interest-rate interaction (`rate_x_sqft`), and one-hot encodings.
3. **Modeling & Evaluation (`src/modeling.py`)** — Trains & compares `Ridge`, `RandomForestRegressor`, and `GradientBoostingRegressor` with 5-fold cross-validation and hold-out test metrics (`RMSE`, `MAE`, `R²`).
4. **Visualization & Reporting (`src/visualization.py`)** — Saves charts (`actual_vs_predicted.png`, `median_price_by_neighborhood.png`, `feature_importances.png`), `reports/metrics.json`, and `reports/model_report.md`.

### Quick Start
```bash
git clone https://github.com/youcef-data/ottawa-housing-forecast.git
cd ottawa-housing-forecast
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the full cleaning + training + reporting pipeline
python -m src.pipeline run

# Predict the price of a specific Ottawa property
python -m src.pipeline predict \
  --neighborhood "The Glebe" \
  --property-type Detached \
  --sqft 2100 --bedrooms 3 --bathrooms 2.5 \
  --year-built 1995 --interest-rate 4.25

# Run automated tests
pytest -v
```

---

## Français

Un **pipeline complet de nettoyage de données, d'économétrie et de machine learning** pour le marché immobilier d'Ottawa : nettoyage automatique de données imparfaites, création de variables hédoniques, comparaison de 3 modèles (`Ridge`, `RandomForest`, `GradientBoosting`), graphiques de diagnostic et prédiction de prix avec intervalle à 90 %.

### Lancement rapide
```bash
git clone https://github.com/youcef-data/ottawa-housing-forecast.git
cd ottawa-housing-forecast
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline run
```

### Note sur les données / Data Note
*The bundled raw dataset (`data/raw/ottawa_housing_raw.csv`) is deterministically simulated (`seed=42`) to reflect realistic Ottawa neighborhood premiums, Bank of Canada interest-rate sensitivity, seasonality, and common real-world data quality issues for educational and portfolio purposes.*
