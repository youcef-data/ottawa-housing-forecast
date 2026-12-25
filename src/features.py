from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

TARGET_COLUMN = "sale_price"


def build_feature_matrix(
    df: pd.DataFrame,
    reference_columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series | None]:
    """Build econometric & ML features from cleaned Ottawa housing records."""
    work = df.copy()
    work["property_age"] = (2024 - work["year_built"]).clip(lower=0)
    work["month_sin"] = np.sin(2 * np.pi * work["sale_month"] / 12.0)
    work["month_cos"] = np.cos(2 * np.pi * work["sale_month"] / 12.0)
    work["sqft_per_bedroom"] = work["sqft"] / work["bedrooms"].clip(lower=1)
    work["rate_x_sqft"] = work["interest_rate_pct"] * work["sqft"]

    feature_cols = [
        "sqft",
        "bedrooms",
        "bathrooms",
        "property_age",
        "interest_rate_pct",
        "month_sin",
        "month_cos",
        "sqft_per_bedroom",
        "rate_x_sqft",
        "neighborhood",
        "property_type",
    ]
    X = pd.get_dummies(
        work[feature_cols],
        columns=["neighborhood", "property_type"],
        dtype=float,
    )

    if reference_columns is not None:
        X = X.reindex(columns=reference_columns, fill_value=0.0)

    y = work[TARGET_COLUMN].astype(float) if TARGET_COLUMN in work.columns else None
    return X, y
