from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NEIGHBORHOOD_PREMIUMS = {
    "The Glebe": 240_000,
    "Westboro": 215_000,
    "Centretown": 105_000,
    "Sandy Hill": 115_000,
    "Alta Vista": 95_000,
    "Kanata": 65_000,
    "Barrhaven": 40_000,
    "Orléans": 30_000,
}

PROPERTY_TYPE_MULTIPLIER = {
    "Detached": 1.18,
    "Semi-Detached": 1.00,
    "Townhouse": 0.90,
    "Condo": 0.78,
}

RAW_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ottawa_housing_raw.csv"


def generate_raw_dataset(
    output_path: Path = RAW_OUTPUT_PATH,
    n_listings: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, realistically messy Ottawa housing dataset."""
    rng = np.random.default_rng(seed)
    neighborhoods = list(NEIGHBORHOOD_PREMIUMS.keys())
    prop_types = list(PROPERTY_TYPE_MULTIPLIER.keys())

    rows = []
    for idx in range(1, n_listings + 1):
        neighborhood = str(rng.choice(neighborhoods))
        prop_type = str(rng.choice(prop_types, p=[0.38, 0.16, 0.24, 0.22]))

        if prop_type == "Detached":
            sqft = int(np.clip(rng.normal(2150, 420), 1200, 3800))
            bedrooms = int(rng.choice([3, 4, 5], p=[0.40, 0.45, 0.15]))
            bathrooms = float(rng.choice([2.0, 2.5, 3.0, 3.5], p=[0.25, 0.35, 0.25, 0.15]))
        elif prop_type == "Semi-Detached":
            sqft = int(np.clip(rng.normal(1650, 260), 1000, 2600))
            bedrooms = int(rng.choice([2, 3, 4], p=[0.15, 0.65, 0.20]))
            bathrooms = float(rng.choice([1.5, 2.0, 2.5, 3.0], p=[0.20, 0.35, 0.35, 0.10]))
        elif prop_type == "Townhouse":
            sqft = int(np.clip(rng.normal(1520, 230), 950, 2400))
            bedrooms = int(rng.choice([2, 3, 4], p=[0.20, 0.65, 0.15]))
            bathrooms = float(rng.choice([1.5, 2.0, 2.5], p=[0.25, 0.40, 0.35]))
        else:
            sqft = int(np.clip(rng.normal(920, 210), 500, 1750))
            bedrooms = int(rng.choice([1, 2, 3], p=[0.40, 0.50, 0.10]))
            bathrooms = float(rng.choice([1.0, 1.5, 2.0], p=[0.45, 0.20, 0.35]))

        year_built = int(rng.integers(1950, 2024))
        sale_month = int(rng.integers(1, 13))
        sale_year = int(rng.choice([2022, 2023, 2024]))
        interest_rate = round(float(np.clip(rng.normal(4.4 if sale_year >= 2023 else 3.1, 0.65), 1.75, 5.50)), 2)

        age = 2024 - year_built
        season_adj = 18_000 * np.sin(2 * np.pi * (sale_month - 3) / 12.0)
        base_price = (
            165_000
            + 265 * sqft
            + 28_000 * bedrooms
            + 22_000 * bathrooms
            + NEIGHBORHOOD_PREMIUMS[neighborhood]
            - 1_100 * age
            - 26_000 * (interest_rate - 3.0)
            + season_adj
        )
        price = base_price * PROPERTY_TYPE_MULTIPLIER[prop_type] + rng.normal(0, 24_000)
        price = float(np.clip(round(price, -2), 260_000, 2_250_000))

        # Format price occasionally as currency string to simulate messy exports
        price_str = f"${price:,.0f}" if rng.random() < 0.35 else f"{price:.0f}"

        rows.append(
            {
                "listing_id": f"OTT-{idx:04d}",
                "neighborhood": neighborhood,
                "property_type": prop_type,
                "sqft": sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "year_built": year_built,
                "sale_year": sale_year,
                "sale_month": sale_month,
                "interest_rate_pct": interest_rate,
                "sale_price": price_str,
            }
        )

    df = pd.DataFrame(rows)

    # Inject realistic raw data defects for the cleaning pipeline to handle
    messy_neighborhoods = {
        "Orléans": "orleans",
        "The Glebe": "the glebe",
        "Westboro": "WESTBORO ",
        "Centretown": "  centretown",
    }
    for orig, messy in messy_neighborhoods.items():
        idxs = df.index[df["neighborhood"] == orig][:8]
        df.loc[idxs, "neighborhood"] = messy

    # Inject missing values
    df.loc[rng.choice(df.index, size=12, replace=False), "sqft"] = np.nan
    df.loc[rng.choice(df.index, size=10, replace=False), "year_built"] = np.nan
    df.loc[rng.choice(df.index, size=8, replace=False), "bathrooms"] = np.nan

    # Inject extreme / impossible outliers
    df.loc[5, "sale_price"] = "$55,000"
    df.loc[18, "sale_price"] = "$7,500,000"
    df.loc[31, "sqft"] = 120
    df.loc[44, "sqft"] = 15_000

    # Inject exact duplicate rows (20 duplicates)
    duplicates = df.sample(n=20, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_raw_dataset()
    print(f"Generated raw dataset at {RAW_OUTPUT_PATH} ({len(generated)} rows)")
