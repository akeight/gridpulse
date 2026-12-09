# GridPulse

## Overview

GridPulse is a machine learning and data engineering project exploring how historical electricity consumption can be used to forecast future demand, identify high-usage periods, and understand changing energy consumption patterns.

The project begins with smart-meter data from one household in France. The current pipeline converts minute-level measurements into hourly demand and uses them to forecast the **next hour’s average active power in kilowatts (kW)**.

**Current findings**

- On 6,641 shared test hours in 2010, XGBoost achieved a mean absolute error of **0.3426 kW**, a **15.2% reduction** over predicting that demand would stay at the previous hour’s level. Random Forest was close behind at **0.3446 kW**.
- A PyTorch LSTM trained on seven days of demand history achieved an MAE of **0.3682 kW** and an RMSE of **0.5285 kW** on 5,913 validation hours in 2009. XGBoost scored **0.3526 kW** and **0.5106 kW** on those same hours.
- Abrupt peaks remain difficult. The LSTM detected **32 of 170** validation peaks. In the separate 2010 test analysis, XGBoost underestimated demand in **89.5%** of the highest-demand hours.

Longer-term work includes 24-hour-ahead forecasting, anomaly detection, and experiments with distribution feeder and transformer data.

## Business Problem

Electricity demand fluctuates throughout the day, across seasons, and in response to household behavior. Forecasting average demand can support resource planning. Anticipating sudden increases poses a different challenge: a model can have low average error while missing the hours of greatest interest.

**Current research question**

> Given electricity measurements through the end of this hour, how accurately can we predict the next hour’s average demand? Do the models still perform well when demand is unusually high?

**Longer-term research question**

> Can historical electricity consumption be used to forecast demand 24 hours ahead more accurately than a seasonal-naive baseline?

**Primary goal:** Build a reproducible data pipeline and evaluate forecasting models against simple historical baselines, using only information available when each forecast is issued.

**Secondary goals**

- Explore daily, weekly, and seasonal electricity consumption patterns.
- Identify when models underestimate demand and measure how often they detect peak hours.
- Evaluate how the amount and recency of historical training data affect performance.
- Investigate whether findings generalize across seasons, households, and eventually grid assets.

### Project Scope

The initial dataset contains measurements from **one household in France**, collected between December 2006 and November 2010. It supports household-level forecasting and analysis of high-consumption periods.

Feeder congestion, equipment stress, and transformer overload are future research questions. Studying them requires additional measurements, equipment characteristics, and, for graph-based models, network connectivity.

## Dataset

**Individual Household Electric Power Consumption**

| Property | Detail |
|---|---|
| Source | UCI Machine Learning Repository |
| Observations | Approximately 2.08 million minute-level records |
| Period | December 2006 through November 2010 |
| Processed series | 34,589 hourly rows |
| License | CC BY 4.0 |

The raw dataset includes global active power, global reactive power, voltage, current intensity, and sub-metering measurements. [Dataset and download](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

### Initial Target Variable

`Global_active_power` measures household active power in kilowatts. The preprocessing pipeline averages the available minute readings within each hour to produce `mean_power_kw`. For modeling, `target_kw` is the hourly mean for hours with all 60 valid readings.

The forecast target is **average power during the next hour**, expressed in kW. Energy consumed over an interval is measured in kWh.

### Missing Data

The preprocessing script parses timestamps, converts active power to numeric values, checks for duplicate valid timestamps, and records the number of valid minute readings in each hour.

The feature pipeline preserves the hourly timeline and marks incomplete hours as missing. This leaves **504 missing target values** across the 34,589 hourly rows and keeps lags aligned to clock time. A 24-hour lag still refers to the same hour yesterday even if an intervening reading is missing.

Missing values also affect model coverage. The LSTM requires a complete sequence of preceding hours, so a single missing hour can make several subsequent forecast windows ineligible. Model comparisons below report the number of timestamps both pipelines could score.

## Project Structure

```text
gridpulse/
├── data/
│   ├── raw/                         # Downloaded UCI data
│   └── processed/                   # Generated hourly Parquet file
├── docs/
│   └── experiments/                 # Model selection, metrics, and findings
├── models/
│   └── xgboost.json                 # Saved XGBoost model included in the repo
├── notebooks/
│   ├── eda.ipynb
│   ├── baselines.ipynb
│   ├── ridge_regression.ipynb
│   ├── random_forest.ipynb
│   ├── xgboost.ipynb
│   ├── model_comparison.ipynb
│   └── lstm.ipynb
├── src/
│   ├── prepare_data.py
│   ├── build_features.py
│   ├── encode_calendar.py
│   ├── evaluate_forecast.py
│   └── train_lstm.py
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Set up the Python environment

From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the LSTM notebook, also install PyTorch. The recorded experiments used PyTorch 2.8.0 on Apple Silicon.

```bash
python -m pip install torch==2.8.0
```

### 2. Download the dataset

Download and extract the [UCI dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Create `data/raw/` and place the extracted file at:

```text
data/raw/household_power_consumption.txt
```

### 3. Run preprocessing

```bash
python src/prepare_data.py
```

The script prints data-quality counts and writes `data/processed/hourly_power.parquet` with three columns: `timestamp`, `mean_power_kw`, and `valid_minutes`.

### 4. Inspect the forecasting features

```bash
python src/build_features.py
```

This prints the feature dimensions, recent rows, and missing-value counts. To explore how demand varies by time of day and day of week, open [the EDA notebook](notebooks/eda.ipynb).

### 5. Run the experiments

Open the notebooks in Jupyter or VS Code with the project environment selected.

| Goal | Notebook |
|---|---|
| Reproduce historical forecasting baselines | [Baselines](notebooks/baselines.ipynb) |
| Train the traditional models | [Ridge](notebooks/ridge_regression.ipynb), [Random Forest](notebooks/random_forest.ipynb), [XGBoost](notebooks/xgboost.ipynb) |
| Compare the selected models on 2010 test data | [Model comparison](notebooks/model_comparison.ipynb) |
| Train and evaluate the sequence-only LSTM | [LSTM](notebooks/lstm.ipynb) |

Run the Ridge and Random Forest notebooks before the model comparison to generate their local model files. The repository includes the [saved XGBoost model](models/xgboost.json).

## Machine Learning Plan

### Phase 1 — Data Engineering and Exploration

**Completed:** Built the minute-to-hour preprocessing pipeline, recorded hourly completeness, and explored demand patterns in the household series. The processed data covers December 16, 2006, at 17:00 through November 26, 2010, at 21:00.

The modeling pipeline uses chronological splits:

| Partition | Period | Purpose |
|---|---|---|
| Training | December 2006 through December 2008 | Fit models and training-derived transformations |
| Validation | January through December 2009 | Select features, model configurations, and sequence lengths |
| Test | January through November 2010 | Evaluate the selected traditional forecasting pipelines |

SQLite storage and SQL-based exploration remain possible extensions. [Preprocessing script](src/prepare_data.py) · [EDA notebook](notebooks/eda.ipynb)

### Phase 2 — Forecasting Baselines

**Completed:** Implemented historical baselines and evaluated the next-hour forecast against hourly persistence. The baselines answer different questions:

| Baseline | Prediction for target hour `t` |
|---|---|
| Hourly naive | Demand observed one hour earlier, `t − 1` |
| Daily seasonal naive | Demand at the same hour yesterday, `t − 24` |
| Weekly seasonal naive | Demand at the same hour last week, `t − 168` |

Hourly persistence is the reference for the final 2010 model comparison. A separate 24-hour-ahead experiment will require a different forecast cutoff. For a forecast issued at `t` for `t + 24`, every demand-derived input must come from `t` or earlier. [Baseline experiments](notebooks/baselines.ipynb)

### Phase 3 — Feature Engineering and Traditional ML

**Completed:** Trained and evaluated Ridge Regression, Random Forest, and XGBoost. The shared feature pipeline provides calendar variables, demand lags at 1, 24, and 168 hours, rolling averages, and the change between the last two observed hours. Each pipeline uses its selected features and encoding.

#### Held-out 2010 results

The test period contained 7,918 hourly rows. All four pipelines were evaluated on the same **6,641 hours**. Missing inputs or targets excluded the remaining 1,277 hours (16.1%). MAE and RMSE are expressed in kW. Lower values indicate smaller errors.

| Model | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| Hourly naive | 0.4039 | 0.6121 |
| Ridge Regression | 0.3595 | 0.5060 |
| Random Forest | 0.3446 | 0.4963 |
| **XGBoost** | **0.3426** | **0.4914** |

XGBoost reduced MAE by **15.2%** and RMSE by **19.7%** relative to hourly persistence. Its MAE advantage over Random Forest was smaller, about **0.6%**. The comparison measures the performance of the selected pipelines, which used different features and could have different eligible training rows.

#### High-demand hours

For this retrospective analysis, high demand means the top 5% of **actual demand on the shared 2010 test hours**. Restricting evaluation to these hours shows how large the misses were when demand was already known to be high.

| Model | Peak MAE (kW) | Peak RMSE (kW) | Actual peaks underestimated |
|---|---:|---:|---:|
| Hourly naive | 1.0859 | 1.3251 | 78.68% |
| Ridge Regression | 1.0064 | 1.1897 | 90.99% |
| Random Forest | 0.9857 | 1.1711 | 92.19% |
| XGBoost | 0.9374 | 1.1307 | 89.49% |

XGBoost had the smallest peak errors, yet its average miss increased from **0.3426 kW overall** to **0.9374 kW during peaks**. The error analysis also found that morning transitions and evening demand were harder to forecast than overnight demand. [Model comparison and error analysis](docs/experiments/gridpulse_model_comparison_findings.md)

### Phase 4 — Temporal Evaluation and Concept Drift

**Completed:** Used chronological evaluation, compared errors by hour of day, and examined the largest observed demand peaks.

**Planned experiments**

- Compare expanding and rolling training windows.
- Evaluate performance by season and under walk-forward validation.
- Test whether recent training data improves performance during changing consumption patterns.
- Examine when missing data excludes forecasts and whether those hours differ systematically from the hours scored.

### Phase 5 — Advanced Modeling and Research Extensions

#### 5.1 — Temporal Deep Learning

**Completed:** Built a sequence-only PyTorch LSTM and tested how much recent demand history it needs. Experiments compared 24-, 48-, and 168-hour lookbacks and examined hidden size, layer count, gradient clipping, and variation across random seeds.

The selected configuration uses **168 consecutive hourly readings**, one LSTM layer, and 64 hidden units to predict the following hour. Scaling parameters were fitted on training data. Windows with a missing input or target were excluded.

##### LSTM vs. XGBoost on matched 2009 validation hours

Both models were scored on the same **5,913 hourly observations**. The LSTM saw historical demand only. XGBoost used engineered demand and calendar features. For this experiment, a peak was defined using **3.045 kW**, the 95th percentile of *training* demand. That fixed threshold allows both peak detection and peak magnitude to be evaluated on validation data.

| Validation metric | LSTM | XGBoost |
|---|---:|---:|
| MAE (kW) | 0.3682 | 0.3526 |
| RMSE (kW) | 0.5285 | 0.5106 |
| R² | 0.5960 | 0.6228 |
| Weighted absolute percentage error | 34.38% | 32.93% |
| Mean bias, predicted minus actual (kW) | +0.0253 | +0.0323 |
| Peak MAE (kW) | 1.3153 | 1.1964 |
| Peak precision | 56.14% | 50.00% |
| Peak recall | 18.82% | 22.94% |
| Peak F1 | 0.2819 | 0.3145 |
| Actual peaks underestimated | 95.88% | 93.53% |

The LSTM correctly flagged **32 of 170 actual peak hours** and missed 138. Its peak alerts were more precise than XGBoost’s, while XGBoost detected more of the actual peaks and had lower error overall. Both models tended to underestimate the size of a peak, including hours they correctly flagged.

The experiment log identifies verification of the saved XGBoost model’s training cutoff as an outstanding check. The matched **2010 LSTM comparison is still pending**. [LSTM experiments and matched validation results](docs/experiments/lstm_experiments.md)

**Next experiments**

- Verify the XGBoost training cutoff, freeze the selected configurations, and run the matched 2010 comparison.
- Test whether calendar inputs improve on the sequence-only LSTM.
- Compare GRU, TCN, and PatchTST using consistent forecast horizons and matched timestamps.
- Track training cost, inference efficiency, and peak-demand performance alongside average error.

#### 5.2 — Graph Neural Networks and Grid Intelligence

**Research question:** Does incorporating physical grid connectivity improve transformer-loading or overload-risk predictions compared with forecasting each asset independently?

Potential architectures include graph convolutional networks (GCN), graph attention networks (GAT), and temporal graph models such as T-GCN. Candidate applications include transformer load forecasting, feeder congestion, and anomaly detection across connected equipment.

These experiments require network topology, node-level measurements, and time-aligned observations. NREL SMART-DS is a candidate dataset for this phase.

#### 5.3 — Generative Models and Synthetic Anomaly Detection

**Research question:** Can physically plausible synthetic rare events improve anomaly detection on real electrical measurements?

1. Establish an anomaly-detection baseline using methods such as Isolation Forest, an autoencoder, or a supervised classifier where labels exist.
2. Identify datasets with documented anomalies, equipment faults, or abnormal loading events.
3. Explore generative approaches, including recurrent or conditional GANs, using only the training partition.
4. Check generated sequences for physical plausibility, temporal consistency, and diversity.
5. Compare detection with and without synthetic augmentation on held-out real observations using precision, recall, F1, and PR-AUC.

The household forecasting results already show a reason to distinguish unusual consumption from an equipment fault. A demand spike can be difficult to forecast even when the household is operating normally.

#### 5.4 — Combined Research Opportunities

Future experiments may combine temporal forecasting, grid connectivity, and rare-event modeling to investigate:

- Anomalies spanning several connected grid components.
- Whether synthetic rare events improve detection across a network.
- Generalization under changing EV adoption, distributed energy resources, weather, and load patterns.
- Whether temporal graph attention adds predictive value over simpler models using the same measurements.

Each extension will need a defined operational target, a suitable dataset, and a baseline that can be evaluated on the same observations.

### Phase 6 — Grid and Transformer Expansion

Potential datasets:

- [SALTLoad](https://data.mendeley.com/datasets/vgmxfs4yk9/2)
- [Residential transformer load dataset](https://www.nature.com/articles/s41597-025-04766-7)
- [NREL SMART-DS synthetic electrical network data](https://catalog.data.gov/dataset/smart-ds-synthetic-electrical-network-data-opendss-models-for-sfo-gso-and-aus)
- [DOE Sup3rLoad](https://catalog.data.gov/dataset/sup3rload-dataset)

Potential research questions:

- Can historical feeder measurements and weather predict high-load events?
- Can transformer loading be forecast relative to equipment capacity?
- Does physical connectivity improve forecasting accuracy across assets?
- How might EV adoption and distributed energy resources change future loading patterns?

## Evaluation Principles

1. **Forecast horizon:** State when each prediction is issued, when its target is observed, and which inputs are available at issuance.
2. **Chronological evaluation:** Train on earlier observations and select models using later validation data. Record which test periods have already informed analysis.
3. **Baseline comparison:** Evaluate learned models against historical forecasts appropriate to the horizon.
4. **Comparable coverage:** Score competing pipelines on shared timestamps and report how many observations missing data excludes.
5. **Peak evaluation:** Report how peaks are defined. A retrospective analysis of the highest observed hours answers a different question from detecting threshold crossings in advance.
6. **Reproducibility:** Record feature definitions, scaling, training cutoffs, model configurations, and random seeds where applicable.
7. **Scope of claims:** Tie findings to the household, time period, and measurements actually evaluated.

## References

Hébrail, G., and Bérard, A. *Individual Household Electric Power Consumption*. UCI Machine Learning Repository. Licensed under CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C58K54)

### GridPulse Experiment Logs

- [Ridge Regression](docs/experiments/ridge_regression.md)
- [Random Forest](docs/experiments/random_forest_experiments.md)
- [XGBoost](docs/experiments/xgboost_experiments.md)
- [Traditional model comparison and final evaluation](docs/experiments/gridpulse_model_comparison_findings.md)
- [LSTM experiments and matched XGBoost comparison](docs/experiments/lstm_experiments.md)

## Research Papers to Explore

These readings inform the project’s methodology and future experiments. The experiment logs above document the work carried out in GridPulse.

### Classical Machine Learning and Forecasting Baselines

1. **Comparative Performance Evaluation of Machine Learning Models for Short-Term Residential Load Forecasting (2026).** Relevant to comparing linear regression, Random Forest, and XGBoost on the UCI household dataset. [Read paper](https://www.icaiit.org/paper.php?paper=14th_ICAIIT_4%2F7_23)
2. **Comparing Peak Electricity Load Forecasting Models for an Industrial and a Residential Building (2026).** Relevant to persistence benchmarks and errors during peak demand. [Read paper](https://www.sciencedirect.com/science/article/pii/S0378475425002629)
3. **Short-Term Load Forecasting Models: A Review of Challenges, Progress, and the Road Ahead (2023).** Background on statistical forecasting, feature engineering, and model selection. [Read paper](https://www.mdpi.com/1996-1073/16/10/4060)
4. **Short-Term Electrical Load Forecasting at a 15-Minute Resolution: A Benchmarking Study (2026).** Relevant to benchmark design across seasonal-naive, statistical, tree-based, and deep learning models. [Read paper](https://www.mdpi.com/1996-1073/19/13/3211)

### Deep Learning Electricity Load Forecasting

1. **Deep Learning for Time Series Forecasting: The Electric Load Case (2019).** Explores recurrent, sequence-to-sequence, feedforward, and temporal convolutional approaches. [Read paper](https://arxiv.org/abs/1907.09207)
2. **A Comparative Assessment of Deep Learning Models for Day-Ahead Load Forecasting (2023).** Relevant to designing day-ahead comparisons across LSTM, N-BEATS, TCN, and other architectures. [Read paper](https://www.sciencedirect.com/science/article/pii/S2352467723001790)
3. **Advances in Deep Learning Approaches for Electricity Load Forecasting: A Systematic Review (2026).** Background on temporal architectures, graph neural networks, and evaluation practices. [Read paper](https://doi.org/10.1109/ICoECIT68303.2026.11497968)
4. **AI-driven Household Electricity Load Forecasting: Challenges, Methods, and Future Directions (2026).** Relevant to household data limitations, model selection, and future research directions. [Read paper](https://link.springer.com/article/10.1007/s10462-026-11583-w)

### Potential Research Directions

The immediate question is whether a sequence model can improve peak detection or magnitude estimates on matched hours. Beyond that, GridPulse will explore how the choice of forecast horizon, available history, and physical grid connectivity affects what can be predicted reliably.

