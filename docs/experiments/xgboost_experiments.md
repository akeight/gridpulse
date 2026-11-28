# GridPulse — XGBoost Experiment Log

**Task:** One-hour-ahead household electricity-demand forecasting, updating hourly.  
**Target:** `target_kw` (kW).  
**Dataset:** UCI Individual Household Electric Power Consumption, aggregated to hourly observations.  
**Training:** Through December 31, 2008.  
**Validation:** January 1–December 31, 2009, subject to feature availability.  
**Held-out test:** 2010 — **not used for model selection**.

## Objective and evaluation protocol

Evaluate gradient-boosted decision trees against the existing hourly-naive, Ridge Regression, and Random Forest candidates. Optimize **validation RMSE** as the primary early-stopping criterion while tracking MAE and performance on actual high-demand hours. Hyperparameter selection uses the 2009 validation set; the 2010 test set remains untouched until final evaluation.

The XGBoost feature matrix uses numeric calendar features (rather than the one-hot calendar transformation used by the saved Ridge and Random Forest artifacts). Core features:

- `hour`, `day_of_week`, `month`, `is_weekend`
- `lag_1`, `lag_24`, `lag_168`
- `rolling_mean_24`, `rolling_mean_3`, `demand_change_1h`

The target is `target_kw`; it is **not** used as a predictor. The XGBoost train and validation datasets were constructed after dropping missing input/target rows. The reported initial shapes were train `(16557, 11)` and validation `(8092, 11)` including target column.

**Environment:** XGBoost 2.1.4; on macOS the XGBoost import initially required installing OpenMP (`brew install libomp`).

## E00 — Initial XGBoost baseline

`XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, objective="reg:squarederror", random_state=42)`.

| Metric | Validation result (kW) |
|---|---:|
| MAE | 0.361206 |
| RMSE | 0.519106 |

**Observation:** A promising baseline, particularly in RMSE relative to previous model families. Direct cross-model comparison requires matching validation timestamps.

## E01 — Learning rate

With `n_estimators=100` and `max_depth=3`, tested learning rates including 0.05, 0.1, 0.2, and 0.3. The best of these reported settings was:

| Learning rate | Trees | MAE | RMSE |
|---:|---:|---:|---:|
| 0.2 | 100 | 0.359177 | 0.517216 |

The exact scores for the other learning rates are not reproduced here because they were not recorded in the available conversation.

## E02 — Number of boosting rounds

Fixed `learning_rate=0.2`, `max_depth=3`.

| Trees | MAE (kW) | RMSE (kW) |
|---:|---:|---:|
| 50 | 0.361933 | 0.520810 |
| **100** | **0.359177** | **0.517216** |
| 200 | 0.359680 | 0.517227 |
| 300 | 0.361453 | 0.519286 |
| 500 | 0.364050 | 0.523422 |

**Observation:** On validation, performance worsened at larger numbers of boosting rounds. This is consistent with overfitting but is not by itself proof; training/validation learning curves would be needed to confirm.

## E03 — Early stopping

Used `n_estimators=500`, `learning_rate=0.2`, `max_depth=3`, `eval_metric="rmse"`, and `early_stopping_rounds=20`, with validation data passed in `eval_set`.

| Best iteration (zero-indexed) | Best trees | MAE (kW) | RMSE (kW) |
|---:|---:|---:|---:|
| 105 | 106 | 0.358556 | 0.516887 |

**Decision:** Keep early stopping for subsequent tuning. It selects the effective number of boosting rounds using validation RMSE, rather than requiring a hand-picked fixed tree count.

## E04 — Initial visual and matched-model comparison

Visualized a week of actual vs. predicted demand (January 5–11, 2009). XGBoost generally tracked daily patterns and demand timing but frequently underestimated large spikes.

Hourly MAE was lowest at roughly 2–3 a.m., rose near 7 a.m., and was greatest around 7–8 p.m. This behavior broadly resembles the prior models' difficult demand periods.

For a comparison across saved Ridge, Random Forest, and XGBoost models, predictions were aligned on a **common validation subset**. Ridge's `rolling_mean_24_recent` was missing for 305 XGBoost-eligible validation timestamps, leaving **7,787 matched observations**. These missing hours were excluded for every model in this specific comparison.

| Model | Matched MAE (kW) | Matched RMSE (kW) |
|---|---:|---:|
| **XGBoost (depth 3)** | **0.360236** | **0.519427** |
| Random Forest | 0.360874 | 0.526553 |
| Ridge | 0.371882 | 0.532847 |
| Hourly naive (`lag_1`) | 0.431587 | 0.657086 |

**Interpretation:** XGBoost led overall; Random Forest was close on hourly MAE and sometimes performed better at individual hours. This compares saved model candidates on equal evaluation timestamps, **not** perfectly controlled identical training sets or preprocessing.

### High-demand performance on matched validation hours

High demand was defined retrospectively as the top 5% of **actual** demand in the matched subset.

| Model | Peak MAE (kW) | Peak RMSE (kW) | Underprediction rate |
|---|---:|---:|---:|
| **XGBoost (depth 3)** | **1.042777** | **1.252537** | 90.5128% |
| Random Forest | 1.095225 | 1.304308 | 91.2821% |
| Ridge | 1.108326 | 1.313042 | 89.7436% |
| Hourly naive | 1.136544 | 1.377570 | 78.7179% |

The models tend to underestimate actual high-demand hours. A lower underprediction frequency alone does not imply better accuracy. Because this group is selected based on actual outcomes, it is a diagnostic of peak forecast error, not a prospective peak-alert evaluation.

## E05 — Maximum tree depth

Fixed `learning_rate=0.2`; used RMSE early stopping with up to 500 rounds and patience 20.

| `max_depth` | Best trees | Validation MAE (kW) | Validation RMSE (kW) |
|---:|---:|---:|---:|
| 2 | 284 | 0.361804 | 0.518234 |
| 3 | 106 | 0.358556 | 0.516887 |
| **4** | **68** | **0.355465** | **0.514361** |
| 5 | 34 | 0.356431 | 0.518375 |
| 6 | 34 | 0.355909 | 0.517127 |

**Decision:** Depth 4 improves both primary metrics relative to depth 3. Greater depth did not improve validation RMSE.

On the same matched high-demand subset:

| Depth | Peak MAE (kW) | Peak RMSE (kW) | Underprediction rate |
|---:|---:|---:|---:|
| 3 | 1.0428 | 1.2525 | 90.51% |
| **4** | **1.0187** | **1.2374** | **88.97%** |

## E06 — Feature importance and ablation

Default XGBoost gain-based feature importance ranked `lag_1` substantially above other inputs (approximately 0.71 normalized importance); `hour` was next (~0.075). `is_weekend` had negligible importance, plausibly because of redundancy with `day_of_week`. Gain is **not** a causal effect or a direct share of accuracy.

Ablated selected features with `max_depth=4`, `learning_rate=0.2`, otherwise fixed training protocol:

| Feature configuration | Number of features | Best trees | MAE (kW) | RMSE (kW) |
|---|---:|---:|---:|---:|
| **All features** | **10** | **68** | **0.355465** | **0.514361** |
| Without `lag_1` | 9 | 66 | 0.369639 | 0.527890 |
| Without `demand_change_1h` | 9 | 65 | 0.357951 | 0.516964 |

**Interpretation:** Both features contribute to validation performance in the presence of the remaining inputs. Removing `lag_1` increased MAE by ~3.99%; removing `demand_change_1h` increased MAE by ~0.70%. Keep the complete 10-feature set.

## E07 — `min_child_weight` tuning

Fixed `learning_rate=0.2`, `max_depth=4`, early stopping on validation RMSE.

| `min_child_weight` | Best trees | MAE (kW) | RMSE (kW) |
|---:|---:|---:|---:|
| **1** | **68** | 0.355465 | **0.514361** |
| 3 | 69 | 0.356460 | 0.514764 |
| 5 | 65 | **0.355172** | 0.514621 |
| 10 | 64 | 0.357089 | 0.515925 |

Additional checks around values 4–8 and 4.0–5.0 found a nearly flat validation metric region for some nearby settings. These extra searches were exploratory and did not improve the selection rationale.

### Final peak-demand comparison: weight 1 vs. weight 5

| Metric | Weight 1 | Weight 5 |
|---|---:|---:|
| Overall validation MAE (kW) | 0.355465 | **0.355172** |
| Overall validation RMSE (kW) | **0.514361** | 0.514621 |
| Matched peak MAE (kW) | **1.018690** | 1.027604 |
| Matched peak RMSE (kW) | **1.237450** | 1.246613 |
| Matched peak underprediction | 88.974359% | **88.717949%** |

**Decision:** Keep **`min_child_weight=1`** because it has the lowest overall RMSE and lower errors on the matched high-demand subset. Weight 5 has a tiny advantage in overall MAE and peak underprediction frequency, but not enough to displace weight 1 for the selected objective.

## Selected validation-stage model

```python
selected_xgb = XGBRegressor(
    n_estimators=500,            # upper limit; early stopping selected 68 trees
    learning_rate=0.2,
    max_depth=4,
    min_child_weight=1,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=20,
    random_state=42,
)
selected_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
```

- **Selected rounds:** 68 (`best_iteration=67`, zero-indexed)
- **Validation MAE:** 0.355465 kW
- **Validation RMSE:** 0.514361 kW
- **Matched peak-demand MAE:** 1.018690 kW
- **Matched peak underprediction:** 88.97%
- **Suggested artifact:** `model_artifacts/xgboost.json` saved from the already-fitted `xgb_depth4` object; confirm actual notebook working directory.

### Caveats and next steps

1. Repeated exploratory choices on the 2009 validation set can overfit model selection to that year. Stop tuning before the held-out 2010 evaluation.
2. The three saved model families differ in original training rows and feature preprocessing. For a strict algorithm comparison, train each chosen configuration once on a common training sample; otherwise describe results as comparisons of existing fitted pipelines.
3. Ensure each artifact receives the same feature definitions, column names/order, and missing-data rules it was trained with. Save feature metadata alongside artifacts.
4. Report both overall and peak-specific metrics on the untouched 2010 test data, with time-series overlays, hourly error curves, and high-demand plots.
5. Sudden demand spikes may be inherently difficult to forecast using only lagged consumption and calendar variables. Avoid claiming that hyperparameter tuning alone can eliminate this limitation.

## Suggested notebook figures to retain

- Actual vs. XGBoost forecast, Jan 5–11, 2009
- XGBoost MAE by hour of day
- Matched four-model MAE by hour of day
- Top ten actual-demand timestamps vs. all four model forecasts
- Feature importance, depth 4
- Tree-depth comparison (MAE/RMSE)
- `min_child_weight` validation MAE/RMSE

*Experiment section numbering can be adjusted to match the headings already present in `xgboost.ipynb`; the results and model-selection reasoning are the substantive record.*
