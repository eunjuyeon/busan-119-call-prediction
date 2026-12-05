# Predicting 119 Emergency Calls from Weather in Busan

**Can daily weather, calendar, and neighborhood demographics predict how many 119 (fire/emergency) calls each district of Busan will receive?**

> Team project (Team 30), *Machine Learning* (COSE362), Korea University, Fall 2025.

---

## Data

- **Daily 119 call counts** per neighborhood (법정동) in Busan, May 2020 – Oct 2023 (~43k rows), with weather observations: min/max temperature, humidity, wind speed, gusts, rainfall
- **Call categories** (traffic-accident EMS, rescue, mountain accidents, water accidents, natural disasters, …) for multi-target modeling
- **Population statistics** per neighborhood (total population, 65+), and **administrative boundary shapefiles** for spatial features

## Approach

1. **Feature engineering** — holidays and pre-holidays, temperature range, typhoon and beach-season indicators; latitude/longitude from shapefiles; PCA on population features
2. **Neighborhood clustering** — hierarchical clustering of districts by call patterns, used as a feature
3. **Transforms** — `log1p` on skewed count targets, one-hot encoding of neighborhoods, scaling
4. **Models compared** — linear regression, KNN, decision tree, random forest, XGBoost; total calls and per-category calls
5. **Validation** — random split vs. **time-based split** to check how well the model forecasts future periods

## Results

| Model / setup | RMSE | MAE | R² |
|---|---|---|---|
| XGBoost, random split | 1.21 | 0.67 | 0.53 |
| XGBoost, time-based CV | 1.28 ± 0.09 | 0.72 ± 0.07 | 0.41 ± 0.07 |

- Location (specific neighborhoods, cluster membership) and population were among the most important features; among weather variables, **wind speed** ranked highest in the random forest.
- Per-category models performed poorly (R² near 0) because daily counts per category are very sparse — predicting the total was far more reliable than predicting each call type.

Detailed analyses (KNN / decision-tree scenario tables for events, weather, and temperature ranges) are in the `*_analysis` CSV/XLSX files.

## Files

| File | Content |
|---|---|
| `기계학습30조.ipynb` | Full pipeline: preprocessing → clustering → scaling → correlation → PCA → models |
| `train_*.csv` | Raw and processed datasets |
| `*_results.csv`, `*_feature_importance.csv` | Model results and feature importances |
| `LSMD_ADM_SECT_UMD_26_*` | Busan neighborhood boundary shapefile |

## Tech stack

Python · pandas · scikit-learn · XGBoost · GeoPandas · SciPy · matplotlib / seaborn
