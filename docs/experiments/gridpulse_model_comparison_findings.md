# GridPulse — Traditional ML Model Comparison and Final Evaluation

## Objective and prediction setup

Forecast the next hour's household electricity demand (kW) using previously observed consumption and calendar information. The task is **one-hour-ahead prediction**, updated hourly, not a full 24-hour-ahead forecast.

Models evaluated:
- Hourly naive (`lag_1`): predict the next hour equals the previous hour.
- Ridge Regression: standardized linear model with engineered and encoded features; negative predictions clipped to zero.
- Random Forest: selected E07-B configuration (250 estimators, max depth 10, min samples leaf 2).
- XGBoost: selected depth-4 configuration (learning rate 0.2, min child weight 1, 68 best boosting rounds chosen by validation early stopping).

## Data and evaluation protocol

- Source: UCI Individual Household Electric Power Consumption, aggregated to hourly readings.
- Training: December 2006 through December 31, 2008.
- Validation/model selection: January–December 2009.
- Held-out test: January 1–November 26, 2010.
- Final test period contains **7,918** hourly rows. A common complete-case sample of **6,641** rows was used for the four-model comparison; **1,277 (16.1%)** rows were excluded due to missing inputs and/or target values. Thus the reported test metrics apply to the common *complete-case subset*, not to all 2010 hours.
- Models were fitted and selected prior to test evaluation; test data were used for final descriptive analysis, not for further tuning.
- Saved models used their original preprocessing conventions: Ridge and Random Forest receive engineered calendar encoding; XGBoost uses numeric calendar inputs. Models were trained with different feature sets and potentially different eligible training rows, so this is a comparison of selected trained pipelines, not a fully controlled algorithm-only comparison.

## Final held-out 2010 test results

All values in kW. Lower MAE and RMSE indicate better forecasting.

| Model | MAE | RMSE |
|---|---:|---:|
| **XGBoost** | **0.342649** | **0.491375** |
| Random Forest | 0.344565 | 0.496321 |
| Ridge Regression | 0.359473 | 0.505982 |
| Hourly naive | 0.403903 | 0.612109 |

XGBoost reduced MAE by approximately **15.17%** and RMSE by **19.72%** relative to hourly naive on the common subset. Its MAE was **0.56%** lower than Random Forest, and its RMSE was **1.00%** lower. These are modest gains over Random Forest, but both models substantially outperform the naive reference.

## High-demand analysis (top 5% actual test demand)

High demand is defined *retrospectively* using the 95th percentile of **actual demand among the 6,641 common test hours**. This is not a prospective peak-alert detection score.

| Model | Peak MAE | Peak RMSE | Underprediction rate |
|---|---:|---:|---:|
| **XGBoost** | **0.937448** | **1.130653** | 89.489489% |
| Random Forest | 0.985665 | 1.171055 | 92.192192% |
| Ridge Regression | 1.006389 | 1.189747 | 90.990991% |
| Hourly naive | 1.085862 | 1.325102 | 78.678679% |

On high-demand hours, XGBoost reduced MAE by approximately **4.89%** relative to Random Forest and RMSE by **3.45%**. Nevertheless, XGBoost underestimated nearly **nine in ten** hours defined as high demand. Lower underprediction *frequency* does not necessarily imply lower error; for example, hourly naive underpredicted less often but had higher peak MAE/RMSE.

## Graphical error analysis

- **Overall MAE/RMSE bar charts:** XGBoost leads, followed closely by Random Forest; Ridge and hourly naive have larger errors.
- **Hourly MAE curves:** The smallest errors tend to occur overnight, particularly around 3–5 a.m. The morning transition near 7 a.m. and evening demand around 6–9 p.m. are difficult for all models. Random Forest is competitive or slightly better at several evening hours; XGBoost performs better at some other hours. The hourly naive baseline is especially weak around morning transitions.
- **Top-ten actual demand hours:** All trained models substantially underestimate several abrupt, extreme spikes. Some hourly naive predictions are closer for individual sustained-demand hours, even though naive is worse overall. The ten points are the highest *hours*, not necessarily independent spike events.
- **Interpretation:** Strong average performance does not eliminate the need to quantify peak misses and temporal failure modes.

## Model selection history (XGBoost)

Validation-year experiments compared learning rates, boosting-round counts, early stopping, maximum depth, feature ablations and `min_child_weight`. Depth 4 with learning rate 0.2, `min_child_weight=1` and validation-selected best iteration 67 (**68 trees**) was retained because it balanced overall and peak-demand error.

Selected XGBoost full validation results: MAE **0.355465 kW**, RMSE **0.514361 kW**. During the matched 2009 high-demand analysis: MAE **1.018690**, RMSE **1.237450**, and underprediction **88.974359%**.

Feature-importance analysis showed that `lag_1` dominated the fitted XGBoost tree-gain ranking. This is a property of split gains, not the percentage of predictions determined by the feature. In ablation experiments, removing `lag_1` increased validation MAE from **0.355465** to **0.369639**; removing `demand_change_1h` increased it to **0.357951**. Both features contribute to the current model, conditional on its other inputs.

## Limitations and interpretation

1. **Missing data and coverage:** 16.1% of nominal 2010 test hours were excluded from the common comparison. Missing readings can propagate into lagged and rolling features. Investigate exclusion patterns and report coverage before generalizing results to continuous real-world operation.
2. **Peak underprediction:** Average-demand accuracy is stronger than high-demand accuracy. Sudden demand increases may not be predictable from calendar and historical consumption alone.
3. **Train-data differences:** Pipelines do not necessarily use identical training features or eligible training rows. Matching evaluation timestamps ensures a shared test sample but does not erase training-design differences.
4. **Selection and evaluation:** 2009 was used extensively for model selection, and 2010 was held back for final testing. Do not tune new configurations based on observed 2010 outcomes.
5. **Forecast horizon:** All metrics refer to one-hour-ahead predictions with observed prior-hour data available at each prediction time. Do not present them as 24-hour multi-step forecasts.
6. **Single household:** Data come from one household and may not generalize to another location, building or energy-usage pattern.

## Model artifacts and reproducibility

Models are stored in project-root `models/`, accessed as `../models` from notebooks:

```text
models/
  ridge.joblib
  random_forest.joblib
  xgboost.json
```

The models are not a substitute for feature engineering code. Preserve `src/build_features.py`, `src/encode_calendar.py`, feature order, target definition, dependency versions and model-selection protocol. The native XGBoost JSON artifact should be loaded using `XGBRegressor.load_model()`; Ridge and Random Forest joblib artifacts should only be loaded from trusted sources.

## Next research phase: sequence models

Compare a small LSTM against the existing traditional-ML benchmarks. Build time-ordered input windows using only information available before the forecast target, fit any scaling parameters on the training period only, preserve chronological splits, and train/choose architecture using the training and 2009 validation periods. Treat the already-examined 2010 test set as an existing reported benchmark rather than a new tuning signal. For a genuinely fresh confirmatory test after further model-development cycles, reserve a new later, untouched dataset or a separate household.

**Research question:** Can an LSTM learn temporal structure beyond engineered lag features and improve one-hour-ahead demand forecasts, particularly during changing consumption patterns?
