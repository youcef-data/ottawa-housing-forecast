from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figures(
    clean_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    feature_importances: List[Tuple[str, float]],
    best_model_name: str,
    output_dir: Path,
) -> List[Path]:
    """Generate and save 3 publication-quality PNG charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Actual vs Predicted
    p1 = output_dir / "actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test / 1000, y_pred / 1000, alpha=0.65, color="#1f77b4", edgecolor="white", s=45)
    min_val = min(float(np.min(y_test)), float(np.min(y_pred))) / 1000
    max_val = max(float(np.max(y_test)), float(np.max(y_pred))) / 1000
    ax.plot([min_val, max_val], [min_val, max_val], "--", color="#d62728", linewidth=2, label="Perfect fit")
    ax.set_title(f"Actual vs. Predicted Sale Price ({best_model_name})")
    ax.set_xlabel("Actual Price ($K CAD)")
    ax.set_ylabel("Predicted Price ($K CAD)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Median Price by Neighborhood
    p2 = output_dir / "median_price_by_neighborhood.png"
    medians = clean_df.groupby("neighborhood")["sale_price"].median().sort_values() / 1000
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(medians.index, medians.values, color="#2ca02c", alpha=0.85)
    ax.set_title("Median Sale Price by Ottawa Neighborhood")
    ax.set_xlabel("Median Sale Price ($K CAD)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Feature Importances
    p3 = output_dir / "feature_importances.png"
    if feature_importances:
        labels = [item[0] for item in reversed(feature_importances)]
        vals = [item[1] for item in reversed(feature_importances)]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(labels, vals, color="#9467bd", alpha=0.85)
        ax.set_title(f"Top Feature Importances ({best_model_name})")
        ax.set_xlabel("Relative Importance")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved
