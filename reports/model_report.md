# Ottawa Housing Forecast — Model Report

## Data Cleaning Audit
- Raw rows: **620**
- Duplicates removed: **20**
- Outliers removed: **4**
- Missing values imputed: **30**
- Clean rows retained: **596**

## Model Comparison

| Model | Test RMSE (CAD) | Test MAE (CAD) | Test R² | 5-Fold CV RMSE (CAD) |
|---|---:|---:|---:|---:|
| Ridge | $31,262 | $24,954 | 0.9877 | $33,885 |
| RandomForest | $61,869 | $48,592 | 0.9518 | $63,579 |
| GradientBoosting | $43,820 | $35,655 | 0.9758 | $46,398 |

**Selected best model:** `Ridge`

## Generated Charts
- `reports/figures/actual_vs_predicted.png`
- `reports/figures/median_price_by_neighborhood.png`
- `reports/figures/feature_importances.png`