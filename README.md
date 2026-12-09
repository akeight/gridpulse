# GridPulse

GridPulse forecasts the next hour’s average electricity demand for one household in France. Each hour, it uses the readings available through that hour to predict the next value in kilowatts (kW). The benchmark to beat is simple: predict that demand will stay at the previous hour’s level.

## Forecasting results

**XGBoost reduced mean absolute error by 15.2% over the previous-hour baseline.** The models trained on data from December 2006 through 2008, used 2009 for model selection, and were evaluated on January–November 2010. All four pipelines were scored on the same 6,641 hours. The other 1,277 hours in the test period lacked a target or required input.

| Model | Test MAE (kW) | Test RMSE (kW) |
|---|---:|---:|
| Previous-hour baseline | 0.4039 | 0.6121 |
| Ridge regression | 0.3595 | 0.5060 |
| Random forest | 0.3446 | 0.4963 |
| **XGBoost** | **0.3426** | **0.4914** |

**Peaks were harder to forecast.** Across the highest 5% of observed demand hours in the test comparison, XGBoost’s mean absolute error rose to 0.9374 kW. It underestimated demand in 89.5% of those hours. [Test results and error analysis](docs/experiments/gridpulse_model_comparison_findings.md)

### LSTM and XGBoost on matched validation hours

The PyTorch LSTM uses the preceding 168 hours of demand to forecast the next hour. XGBoost uses calendar, lag and rolling-demand features. Both pipelines were scored on the same **5,913 hours in 2009**. The peak threshold was **3.045 kW**, the 95th percentile of training demand.

| Validation metric | LSTM | XGBoost |
|---|---:|---:|
| Mean absolute error (kW) | 0.3682 | 0.3526 |
| Root mean squared error (kW) | 0.5285 | 0.5106 |
| R² | 0.5960 | 0.6228 |
| Weighted absolute percentage error | 34.38% | 32.93% |
| Mean bias, predicted minus actual (kW) | +0.0253 | +0.0323 |
| Peak mean absolute error (kW) | 1.3153 | 1.1964 |
| Peak precision | 56.14% | 50.00% |
| Peak recall | 18.82% | 22.94% |
| Peak F1 | 0.2819 | 0.3145 |
| Actual peaks with demand underestimated | 95.88% | 93.53% |

The LSTM correctly flagged 32 of 170 actual peak hours. Its peak alerts were more precise than XGBoost’s, while XGBoost caught more peaks and had lower average error. The 2010 LSTM test comparison is still pending, as is verification of the saved XGBoost model’s training cutoff. [LSTM experiment log](docs/experiments/lstm_experiments.md)

## Data pipeline

The source contains about 2.08 million minute-level readings from December 2006 to November 2010. Preprocessing groups active-power readings into 34,589 hourly rows and records the number of valid minutes in each hour. Feature engineering keeps the hourly timeline intact and treats hours with fewer than 60 valid readings as missing. This keeps a 24-hour lag aligned to the same hour yesterday even when readings are missing. [Preprocessing](src/prepare_data.py) · [Feature engineering](src/build_features.py)

**Dataset credit:** Georges Hebrail and Alice Berard, *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, CC BY 4.0. [Dataset and download](https://doi.org/10.24432/C58K54)

## Run locally

From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Download and extract the UCI dataset linked above. Place `household_power_consumption.txt` in `data/raw/`, then run:

```bash
python src/prepare_data.py
python src/build_features.py
```

The first command writes `data/processed/hourly_power.parquet` with the columns `timestamp`, `mean_power_kw` and `valid_minutes`. The second prints a preview of the forecasting features and their missing-value counts.

Open the notebooks in Jupyter or VS Code with the project environment selected. For the LSTM notebook, also install PyTorch (`python -m pip install torch`; the recorded experiments used PyTorch 2.8.0).

| To explore | Start here |
|---|---|
| Demand patterns and seasonal baselines | [Exploratory analysis](notebooks/eda.ipynb) · [Baselines](notebooks/baselines.ipynb) |
| Train the tabular models | [Ridge](notebooks/ridge_regression.ipynb) · [Random forest](notebooks/random_forest.ipynb) · [XGBoost](notebooks/xgboost.ipynb) |
| Compare the saved models | [Model comparison](notebooks/model_comparison.ipynb). Run the Ridge and random forest notebooks first to generate their local model files. The [XGBoost model](models/xgboost.json) is included. |
| Train and evaluate the sequence model | [LSTM notebook](notebooks/lstm.ipynb) · [Training functions](src/train_lstm.py) |

## Research directions

- Verify the XGBoost training cutoff, freeze the selected pipelines and compare XGBoost and LSTM on matching 2010 timestamps.
- Extend the forecasting horizon to 24 hours and evaluate against daily and weekly seasonal baselines using only information available when the forecast is issued.
- Explore GRU, TCN and PatchTST models, seasonal error patterns, changing training windows and anomaly detection.
- Investigate feeder demand and transformer loading with datasets that include equipment measurements and network topology, such as [NREL SMART-DS](https://catalog.data.gov/dataset/smart-ds-synthetic-electrical-network-data-opendss-models-for-sfo-gso-and-aus).

<details>
<summary>Further reading and candidate datasets</summary>

**Forecasting methods**

- [Comparative Performance Evaluation of Machine Learning Models for Short-Term Residential Load Forecasting](https://www.icaiit.org/paper.php?paper=14th_ICAIIT_4%2F7_23)
- [Comparing Peak Electricity Load Forecasting Models for an Industrial and a Residential Building](https://www.sciencedirect.com/science/article/pii/S0378475425002629)
- [Short-Term Load Forecasting Models: A Review of Challenges, Progress, and the Road Ahead](https://www.mdpi.com/1996-1073/16/10/4060)
- [Short-Term Electrical Load Forecasting at a 15-Minute Resolution: A Benchmarking Study](https://www.mdpi.com/1996-1073/19/13/3211)
- [Deep Learning for Time Series Forecasting: The Electric Load Case](https://arxiv.org/abs/1907.09207)
- [A Comparative Assessment of Deep Learning Models for Day-Ahead Load Forecasting](https://www.sciencedirect.com/science/article/pii/S2352467723001790)
- [Advances in Deep Learning Approaches for Electricity Load Forecasting: A Systematic Review](https://doi.org/10.1109/ICoECIT68303.2026.11497968)
- [AI-driven Household Electricity Load Forecasting: Challenges, Methods, and Future Directions](https://link.springer.com/article/10.1007/s10462-026-11583-w)

**Additional datasets**

- [SALTLoad](https://data.mendeley.com/datasets/vgmxfs4yk9/2)
- [Residential transformer load dataset](https://www.nature.com/articles/s41597-025-04766-7)
- [DOE Sup3rLoad](https://catalog.data.gov/dataset/sup3rload-dataset)

</details>
