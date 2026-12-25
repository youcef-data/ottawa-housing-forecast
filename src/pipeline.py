from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.cleaning import clean_housing_data
from src.modeling import predict_price, train_and_evaluate
from src.visualization import save_figures

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ottawa_housing_raw.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ottawa_housing_clean.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def run_pipeline() -> None:
    raw_df = pd.read_csv(RAW_DATA_PATH)
    clean_df, audit = clean_housing_data(raw_df)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(PROCESSED_DATA_PATH, index=False)

    result = train_and_evaluate(clean_df)
    save_figures(
        clean_df=clean_df,
        y_test=result.y_test,
        y_pred=result.y_pred_test,
        feature_importances=result.feature_importances,
        best_model_name=result.best_model_name,
        output_dir=FIGURES_DIR,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "audit": audit.to_dict(),
        "best_model": result.best_model_name,
        "residual_std_cad": result.residual_std,
        "models": [m.to_dict() for m in result.metrics],
        "top_features": [
            {"feature": name, "importance": imp} for name, imp in result.feature_importances
        ],
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# Ottawa Housing Forecast — Model Report",
        "",
        "## Data Cleaning Audit",
        f"- Raw rows: **{audit.rows_raw}**",
        f"- Duplicates removed: **{audit.duplicates_removed}**",
        f"- Outliers removed: **{audit.outliers_removed}**",
        f"- Missing values imputed: **{audit.missing_imputed}**",
        f"- Clean rows retained: **{audit.rows_clean}**",
        "",
        "## Model Comparison",
        "",
        "| Model | Test RMSE (CAD) | Test MAE (CAD) | Test R² | 5-Fold CV RMSE (CAD) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in result.metrics:
        lines.append(
            f"| {m.name} | ${m.rmse:,.0f} | ${m.mae:,.0f} | {m.r2:.4f} | ${m.cv_rmse_mean:,.0f} |"
        )
    lines.extend(
        [
            "",
            f"**Selected best model:** `{result.best_model_name}`",
            "",
            "## Generated Charts",
            "- `reports/figures/actual_vs_predicted.png`",
            "- `reports/figures/median_price_by_neighborhood.png`",
            "- `reports/figures/feature_importances.png`",
        ]
    )
    (REPORTS_DIR / "model_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Pipeline complete! Best model: {result.best_model_name}")
    for m in result.metrics:
        print(f"  - {m.name:<18} RMSE=${m.rmse:>9,.0f} | MAE=${m.mae:>8,.0f} | R²={m.r2:.4f}")


def run_predict(args: argparse.Namespace) -> None:
    raw_df = pd.read_csv(RAW_DATA_PATH)
    clean_df, _ = clean_housing_data(raw_df)
    result = train_and_evaluate(clean_df)
    pred = predict_price(
        training_result=result,
        neighborhood=args.neighborhood,
        property_type=args.property_type,
        sqft=args.sqft,
        bedrooms=args.bedrooms,
        bathrooms=args.bathrooms,
        year_built=args.year_built,
        interest_rate_pct=args.interest_rate,
        sale_month=args.month,
    )
    print(f"Model: {result.best_model_name}")
    print(f"Property: {args.property_type} in {args.neighborhood} ({args.sqft} sqft, {args.bedrooms}bd/{args.bathrooms}ba, built {args.year_built})")
    print(f"Estimated Price: ${pred['predicted_price']:,.0f} CAD")
    print(f"90% Prediction Interval: ${pred['lower_90']:,.0f} – ${pred['upper_90']:,.0f} CAD")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ottawa housing data cleaning & forecasting pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("run", help="Run full ETL, model training, evaluation, and reporting.")

    p_pred = subparsers.add_parser("predict", help="Predict price for a single property.")
    p_pred.add_argument("--neighborhood", required=True)
    p_pred.add_argument("--property-type", dest="property_type", required=True)
    p_pred.add_argument("--sqft", type=int, required=True)
    p_pred.add_argument("--bedrooms", type=int, required=True)
    p_pred.add_argument("--bathrooms", type=float, required=True)
    p_pred.add_argument("--year-built", dest="year_built", type=int, required=True)
    p_pred.add_argument("--interest-rate", dest="interest_rate", type=float, required=True)
    p_pred.add_argument("--month", type=int, default=6)

    args = parser.parse_args()
    if args.command == "run":
        run_pipeline()
    elif args.command == "predict":
        run_predict(args)


if __name__ == "__main__":
    main()
