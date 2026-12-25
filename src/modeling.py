from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_feature_matrix


@dataclass(frozen=True)
class ModelMetrics:
    name: str
    rmse: float
    mae: float
    r2: float
    cv_rmse_mean: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingResult:
    best_model_name: str
    best_model: Any
    feature_columns: List[str]
    metrics: List[ModelMetrics]
    residual_std: float
    y_test: np.ndarray
    y_pred_test: np.ndarray
    feature_importances: List[Tuple[str, float]]


def _candidate_models() -> Dict[str, Any]:
    return {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=2.0))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=180, max_depth=14, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=160, learning_rate=0.07, max_depth=4, random_state=42
        ),
    }


def train_and_evaluate(clean_df: pd.DataFrame) -> TrainingResult:
    """Train 3 regression models, evaluate on hold-out test set & 5-fold CV."""
    X, y = build_feature_matrix(clean_df)
    assert y is not None
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    best_name = ""
    best_model = None
    best_rmse = float("inf")
    best_preds = np.array([])
    all_metrics: List[ModelMetrics] = []

    for name, model in _candidate_models().items():
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
        )
        cv_rmse_mean = float(-np.mean(cv_scores))

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        all_metrics.append(
            ModelMetrics(
                name=name,
                rmse=round(rmse, 2),
                mae=round(mae, 2),
                r2=round(r2, 4),
                cv_rmse_mean=round(cv_rmse_mean, 2),
            )
        )

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
            best_preds = preds

    residuals = y_test.to_numpy() - best_preds
    residual_std = float(np.std(residuals, ddof=1))

    # Extract feature importances / standardized coefficients
    importances: List[Tuple[str, float]] = []
    if hasattr(best_model, "feature_importances_"):
        raw_imp = best_model.feature_importances_
        importances = sorted(
            zip(feature_columns, [round(float(v), 4) for v in raw_imp]),
            key=lambda pair: pair[1],
            reverse=True,
        )[:10]
    elif hasattr(best_model, "named_steps") and "reg" in best_model.named_steps:
        coefs = np.abs(best_model.named_steps["reg"].coef_)
        total = float(np.sum(coefs)) or 1.0
        importances = sorted(
            zip(feature_columns, [round(float(v / total), 4) for v in coefs]),
            key=lambda pair: pair[1],
            reverse=True,
        )[:10]

    return TrainingResult(
        best_model_name=best_name,
        best_model=best_model,
        feature_columns=feature_columns,
        metrics=all_metrics,
        residual_std=round(residual_std, 2),
        y_test=y_test.to_numpy(),
        y_pred_test=best_preds,
        feature_importances=importances,
    )


def predict_price(
    training_result: TrainingResult,
    neighborhood: str,
    property_type: str,
    sqft: int,
    bedrooms: int,
    bathrooms: float,
    year_built: int,
    interest_rate_pct: float,
    sale_month: int = 6,
) -> Dict[str, float]:
    """Predict price and 90% residual-based interval for a single Ottawa property."""
    sample = pd.DataFrame(
        [
            {
                "neighborhood": neighborhood,
                "property_type": property_type,
                "sqft": sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "year_built": year_built,
                "sale_month": sale_month,
                "interest_rate_pct": interest_rate_pct,
            }
        ]
    )
    X_sample, _ = build_feature_matrix(sample, reference_columns=training_result.feature_columns)
    estimate = float(training_result.best_model.predict(X_sample)[0])
    margin = 1.645 * training_result.residual_std
    return {
        "predicted_price": round(estimate, -2),
        "lower_90": round(max(100_000.0, estimate - margin), -2),
        "upper_90": round(estimate + margin, -2),
    }
