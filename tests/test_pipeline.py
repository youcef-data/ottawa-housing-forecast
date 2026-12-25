from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.cleaning import clean_housing_data
from src.features import build_feature_matrix
from src.modeling import predict_price, train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ottawa_housing_raw.csv"


def test_cleaning_removes_defects_and_zero_nans() -> None:
    raw = pd.read_csv(RAW_DATA_PATH)
    clean, report = clean_housing_data(raw)

    assert report.rows_raw == 620
    assert report.duplicates_removed == 20
    assert report.outliers_removed >= 4
    assert report.missing_imputed >= 20
    assert report.rows_clean == len(clean)
    assert not clean.isna().any().any()
    assert clean["listing_id"].is_unique
    assert clean["sale_price"].between(150_000, 4_000_000).all()
    assert clean["sqft"].between(300, 8_000).all()
    # Canonicalized neighborhoods (exact 8 neighborhoods)
    assert len(set(clean["neighborhood"].unique())) == 8
    assert "Orléans" in set(clean["neighborhood"].unique())
    assert "orleans" not in set(clean["neighborhood"].unique())


def test_feature_matrix_shape_and_alignment() -> None:
    raw = pd.read_csv(RAW_DATA_PATH)
    clean, _ = clean_housing_data(raw)
    X, y = build_feature_matrix(clean)
    assert y is not None
    assert len(X) == len(clean) == len(y)
    assert "property_age" in X.columns
    assert "rate_x_sqft" in X.columns
    assert not X.isna().any().any()

    X_single, _ = build_feature_matrix(clean.iloc[[0]], reference_columns=list(X.columns))
    assert list(X_single.columns) == list(X.columns)


def test_model_training_accuracy_and_sanity() -> None:
    raw = pd.read_csv(RAW_DATA_PATH)
    clean, _ = clean_housing_data(raw)
    result = train_and_evaluate(clean)

    best_metric = next(m for m in result.metrics if m.name == result.best_model_name)
    assert best_metric.r2 >= 0.80
    assert len(result.metrics) == 3
    assert len(result.feature_importances) >= 5

    # Sanity check: The Glebe should be more expensive than Barrhaven for identical specs
    glebe = predict_price(result, "The Glebe", "Detached", 2100, 3, 2.5, 1995, 4.25)
    barrhaven = predict_price(result, "Barrhaven", "Detached", 2100, 3, 2.5, 1995, 4.25)
    assert glebe["predicted_price"] > barrhaven["predicted_price"]
    assert glebe["lower_90"] < glebe["predicted_price"] < glebe["upper_90"]

    # Sanity check: larger sqft -> higher price
    small = predict_price(result, "Kanata", "Detached", 1500, 3, 2.0, 2010, 4.0)
    large = predict_price(result, "Kanata", "Detached", 2800, 3, 2.0, 2010, 4.0)
    assert large["predicted_price"] > small["predicted_price"]


def test_cli_run_and_predict_end_to_end() -> None:
    run_proc = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "run"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Pipeline complete!" in run_proc.stdout
    assert (PROJECT_ROOT / "data" / "processed" / "ottawa_housing_clean.csv").exists()
    assert (PROJECT_ROOT / "reports" / "metrics.json").exists()
    assert (PROJECT_ROOT / "reports" / "model_report.md").exists()
    assert (PROJECT_ROOT / "reports" / "figures" / "actual_vs_predicted.png").exists()

    metrics = json.loads((PROJECT_ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_model"] in ("Ridge", "RandomForest", "GradientBoosting")

    pred_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.pipeline",
            "predict",
            "--neighborhood",
            "The Glebe",
            "--property-type",
            "Detached",
            "--sqft",
            "2100",
            "--bedrooms",
            "3",
            "--bathrooms",
            "2.5",
            "--year-built",
            "1995",
            "--interest-rate",
            "4.25",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Estimated Price:" in pred_proc.stdout
    assert "90% Prediction Interval:" in pred_proc.stdout
