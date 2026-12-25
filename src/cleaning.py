from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

NEIGHBORHOOD_MAP = {
    "the glebe": "The Glebe",
    "glebe": "The Glebe",
    "westboro": "Westboro",
    "centretown": "Centretown",
    "sandy hill": "Sandy Hill",
    "alta vista": "Alta Vista",
    "kanata": "Kanata",
    "barrhaven": "Barrhaven",
    "orleans": "Orléans",
    "orléans": "Orléans",
}

PROPERTY_TYPE_MAP = {
    "detached": "Detached",
    "semi-detached": "Semi-Detached",
    "semi detached": "Semi-Detached",
    "townhouse": "Townhouse",
    "condo": "Condo",
}


@dataclass(frozen=True)
class CleaningAuditReport:
    rows_raw: int
    duplicates_removed: int
    outliers_removed: int
    missing_imputed: int
    rows_clean: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def _parse_currency(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _standardize_neighborhood(val: object) -> str:
    text = str(val).strip().lower()
    return NEIGHBORHOOD_MAP.get(text, str(val).strip().title())


def _standardize_property_type(val: object) -> str:
    text = str(val).strip().lower()
    return PROPERTY_TYPE_MAP.get(text, str(val).strip().title())


def clean_housing_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningAuditReport]:
    """Clean messy Ottawa housing export data and return ``(clean_df, audit_report)``."""
    df = raw_df.copy()
    rows_raw = len(df)

    # 1. Remove duplicate listings
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["listing_id"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # 2. Standardize categorical strings
    df["neighborhood"] = df["neighborhood"].apply(_standardize_neighborhood)
    df["property_type"] = df["property_type"].apply(_standardize_property_type)

    # 3. Parse numeric & currency columns
    df["sale_price"] = _parse_currency(df["sale_price"])
    for col in ("sqft", "bedrooms", "bathrooms", "year_built", "sale_year", "sale_month", "interest_rate_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Drop invalid price / extreme outliers before imputing
    before_outliers = len(df)
    valid_price = df["sale_price"].between(150_000, 4_000_000)
    valid_sqft = df["sqft"].isna() | df["sqft"].between(300, 8_000)
    df = df[valid_price & valid_sqft].reset_index(drop=True)
    outliers_removed = before_outliers - len(df)

    # 5. Impute remaining missing values with group medians (fallback: global median)
    missing_imputed = 0
    for col in ("sqft", "year_built", "bathrooms"):
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            group_medians = df.groupby("property_type")[col].transform("median")
            df[col] = df[col].fillna(group_medians).fillna(df[col].median())
            missing_imputed += n_missing

    # Enforce integer/float types cleanly
    df["sqft"] = df["sqft"].round(0).astype(int)
    df["bedrooms"] = df["bedrooms"].round(0).astype(int)
    df["year_built"] = df["year_built"].round(0).astype(int)
    df["sale_year"] = df["sale_year"].round(0).astype(int)
    df["sale_month"] = df["sale_month"].round(0).astype(int)
    df["bathrooms"] = df["bathrooms"].astype(float)
    df["sale_price"] = df["sale_price"].round(2).astype(float)

    # Sanity check: zero missing values remain
    if df.isna().any().any():
        df = df.dropna().reset_index(drop=True)

    report = CleaningAuditReport(
        rows_raw=rows_raw,
        duplicates_removed=duplicates_removed,
        outliers_removed=outliers_removed,
        missing_imputed=missing_imputed,
        rows_clean=len(df),
    )
    return df, report
