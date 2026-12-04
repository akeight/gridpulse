# GridPulse — LSTM Experiment Log

**Project:** GridPulse — one-hour-ahead household electricity demand forecasting  
**Status:** Sequence-only LSTM baseline selected; feature experimentation next  
**Development platform:** PyTorch 2.8.0, Apple Silicon MPS  
**Notebook:** `notebooks/lstm.ipynb`  
**Reusable training functions:** `src/train_lstm.py`  
**Selected checkpoint:** `models/lstm_168h.pt`

## Objective

Evaluate whether an LSTM can learn useful temporal patterns directly from historical hourly electricity consumption, without the hand-engineered calendar and lag inputs used by our Ridge, Random Forest, and XGBoost models. Establish a reproducible sequence-only LSTM baseline before adding calendar features or comparing recurrent architectures.

**Forecast horizon:** The next hour (`t`) from observed demand through `t − 1`. This is **one-hour-ahead forecasting**, not a simultaneous 24-hour forecast.

## Data and evaluation protocol

- **Source:** UCI household electricity consumption data, aggregated to hourly demand (`target_kw`).
- **Available series:** 34,589 hourly rows, from 2006-12-16 17:00 to 2010-11-26 21:00; 504 missing target readings.
- **Train:** Through 2008-12-31 23:00.
- **Validation / model selection:** 2009-01-01 through 2009-12-31.
- **Held-out test:** 2010; **not evaluated during E00–E07**.
- **Sequence construction:** Sliding windows of the preceding *N* consecutive hourly readings; target is the following hour. A sample is excluded if any input reading or target is missing, or timestamps are not hourly-contiguous.
- **Validation history:** Historical readings immediately before 2009 can be included as context, without including future targets in inputs.
- **Scaling:** `StandardScaler` fitted only on observed training-period target readings; the same scaler transforms input windows and targets in validation. Training mean **1.1097499869 kW**, standard deviation **0.9649706631 kW**. Metrics are reported after conversion back to kW unless explicitly labeled scaled MSE.
- **Baseline optimization:** Adam, MSE loss, batch size 64, max 50 epochs, early stopping patience 7 with `min_delta=1e-4`, and restore-best-weights behavior. Gradient clipping was added *as an experiment* at E06.
- **Network:** PyTorch `nn.LSTM` followed by a linear layer producing one continuous output. Earlier experiments used one recurrent layer; E07 compared one and two stacked layers.

### Sequence availability

| Input lookback | Training sequences | Validation sequences |
|---|---:|---:|
| 24 hours | 16,912 | 8,265 |
| 48 hours | 16,028 | 7,857 |
| 168 hours | 11,919 | 5,913 |

Longer complete-case windows exclude more observations; comparisons across different lookbacks must use matched target timestamps. Model runs with different lookbacks also use different training examples.

## E00 — Initial 24-hour LSTM baseline

**Hypothesis:** The preceding 24 hourly readings contain enough information for the LSTM to learn daily patterns.

**Configuration:** 24-hour window, 1 input feature, 1 LSTM layer, 32 hidden units, Adam learning rate 0.001, batch size 64, no gradient clipping; training settings above.

| Result | Value |
|---|---:|
| Best epoch | 33 |
| Early stopping | Epoch 40 |
| Best validation MSE (scaled) | 0.32380 |
| Validation MAE | 0.376208 kW |
| Validation RMSE | 0.549105 kW |

**Observation:** The network tracks broad daily demand changes but substantially underestimates some abrupt peaks. The training-loss curve decreased, while validation loss plateaued and fluctuated. Validation loss was lower than training loss; this alone does not establish leakage or a problem, since the time periods differ.

## E01 — Extend history to 48 hours

**Change:** Increase the input sequence length from 24 to 48 hours; retain the 32-unit, single-layer architecture and optimizer settings.

| Result | Value |
|---|---:|
| Best epoch | 16 |
| Early stopping | Epoch 23 |
| Best validation MSE (scaled) | 0.31676 |
| Validation MAE, E01's valid rows | 0.374180 kW |
| Validation RMSE, E01's valid rows | 0.543101 kW |

**Matched E00/E01 validation timestamps:**

| Model | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| E00 — 24h | 0.377716 | 0.550617 |
| E01 — 48h | **0.374180** | **0.543101** |

**Interpretation:** On matching validation timestamps, 48-hour context improved MAE by approximately **0.94%** and RMSE by **1.37%**. Time-series plots showed the two models often make similar forecasts; neither consistently predicted sharp peaks correctly.

## E02 — Extend history to 168 hours

**Change:** Increase the lookback to one week (168 hours), keeping 1 LSTM layer, 32 hidden units, Adam at 0.001, and the original training procedure.

| Result | Value |
|---|---:|
| Best epoch | 28 |
| Early stopping | Epoch 35 |
| Best validation MSE (scaled) | 0.30702 |
| Validation MAE, E02's valid rows | 0.367009 kW |
| Validation RMSE, E02's valid rows | 0.534684 kW |

**Interpretation:** The best *unmatched-subset* validation metrics among E00–E02 were obtained with 168-hour context, despite substantially fewer usable windows. A temporary train/validation loss increase appeared around epoch 31; the best weights from epoch 28 were restored. The record does **not** include final common-timestamp metrics for all three lookbacks, so the effect of sequence length is promising but not fully isolated.

## E03 — Hidden-state size search (168-hour context)

**Change:** Vary `hidden_size` while retaining the single-layer 168-hour LSTM, Adam at 0.001, batch size 64, and patience 7. Each setting was initially evaluated with a single training run; this is not sufficient to establish robust rankings.

### Broad search

| Hidden units | Best epoch | Validation MSE (scaled) | Validation RMSE (kW) |
|---|---:|---:|---:|
| 16 | 49 | 0.307951 | 0.535494 |
| 32 | 28 | 0.307020 | 0.534684 |
| 64 | 18 | **0.305984** | **0.533782** |
| 128 | 10 | 0.313246 | 0.540079 |

### Focused search

| Hidden units | Best epoch | Validation MSE (scaled) | Validation RMSE (kW) |
|---|---:|---:|---:|
| 55 | 22 | **0.303422** | **0.531542** |
| 64 | 18 | 0.305984 | 0.533782 |
| 70 | 28 | 0.307964 | 0.535506 |
| 80 | 18 | 0.305655 | 0.533494 |
| 100 | 5 | 0.322664 | 0.548137 |

**Interpretation:** 55 units gave the lowest single-run RMSE in the focused search, but differences were small and not monotonic with width. This prompted testing across multiple seeds rather than selecting 55 based on one run.

## E04 — Adam learning-rate search

**Change:** Keep the 168-hour input and compare learning rates for two promising hidden sizes. Other settings unchanged; no gradient clipping yet.

### 64 hidden units

| Adam learning rate | Best epoch | Validation RMSE (kW) |
|---|---:|---:|
| 0.0003 | 19 | 0.538522 |
| **0.001** | **18** | **0.533782** |
| 0.003 | 8 | 0.549493 |

### 55 hidden units

| Adam learning rate | Best epoch | Validation RMSE (kW) |
|---|---:|---:|
| 0.0005 | 26 | 0.532946 |
| 0.0008 | 19 | 0.536456 |
| **0.001** | **22** | **0.531542** |
| 0.002 | 12 | 0.541928 |

**Interpretation:** Learning rate 0.001 was best among the values tested for each width. Larger rates generally gave worse validation results in these runs; this does not prove they are always unstable. Adam was retained.

## E05 — Random-seed stability: 55 vs. 64 hidden units

**Change:** Repeat each architecture with seeds 42, 123, and 2026; use a seeded `DataLoader` generator to control shuffle order in addition to model initialization. Still 168 hours, one LSTM layer, Adam at 0.001, batch size 64, without clipping.

| Hidden units | Seed 42 RMSE | Seed 123 RMSE | Seed 2026 RMSE | Mean RMSE | Sample SD |
|---|---:|---:|---:|---:|---:|
| 55 | 0.531805 | 0.540528 | 0.541789 | 0.538041 | ~0.00544 |
| 64 | 0.543016 | 0.530828 | 0.538042 | **0.537295** | ~0.00614 |

All RMSE values are in kW.

**Interpretation:** Relative performance changed by seed, and the mean difference (~0.00075 kW) was much smaller than run-to-run variability. There was no convincing evidence that 55 was reliably better than 64. **64 hidden units** was adopted as the practical provisional width. Results using a separately seeded DataLoader need not exactly reproduce the earlier one-off seed-42 run; MPS can also show some nondeterminism.

## E06 — Gradient clipping

**Change:** Make gradient clipping optional in `src/train_lstm.py` via `max_grad_norm`; compare no clipping against `torch.nn.utils.clip_grad_norm_(..., max_norm=1.0)` after `loss.backward()` and before `optimizer.step()`. Use 64 hidden units, one layer, 168-hour context, Adam 0.001, batch size 64, and the same three seeds.

| Seed | No clipping RMSE (kW) | Clipping at 1.0 RMSE (kW) |
|---|---:|---:|
| 42 | 0.543016 | **0.528919** |
| 123 | 0.530828 | **0.528497** |
| 2026 | **0.538042** | 0.538202 |
| **Mean** | **0.537295** | **0.531873** |

**Interpretation:** Clipping improved mean RMSE by about **1.0%** over three seeds, but not every seed improved. This is evidence for using clipping provisionally, **not** proof that exploding gradients caused earlier loss spikes; actual gradient norms were not logged.

## E07 — Number of stacked LSTM layers

**Change:** Compare 1 and 2 LSTM layers, each with 64 hidden units, retaining 168-hour sequences, Adam at 0.001, batch size 64, clipping at 1.0, patience 7, and seeds 42/123/2026. The two-layer model uses 64 → 64 hidden units (no width tapering).

| Layers | Seed | Best epoch | Best validation MSE (scaled) | Validation RMSE (kW) |
|---|---:|---:|---:|---:|
| 1 | 42 | 23 | 0.30044 | 0.528919 |
| 1 | 123 | 20 | 0.29996 | **0.528497** |
| 1 | 2026 | 10 | 0.31107 | 0.538202 |
| 2 | 42 | 23 | 0.30303 | 0.531201 |
| 2 | 123 | 20 | 0.30051 | 0.528983 |
| 2 | 2026 | 20 | 0.30432 | 0.532327 |

| Architecture | Mean RMSE (kW) | Approx. sample SD | Trainable parameters |
|---|---:|---:|---:|
| 1 layer × 64 units | 0.531873 | 0.0055 | 17,217 |
| 2 layers × 64 units | **0.530837** | ~0.0018 | 50,497 |

**Interpretation:** Two layers had a *slightly* lower mean RMSE (~0.2%) and smaller observed variability across these three runs, but the one-layer model won two of three paired seeds and used approximately one-third as many parameters. We retained **one layer** as the practical sequence-only baseline. The data does not establish a general superiority of either architecture.

## E08 — Batch-size tuning (not run)

Batch sizes 32, 64, and 128 were considered, but the experiment was **deliberately skipped** to avoid low-value additional hyperparameter search. Batch size remains **64**. No E08 scores should be reported.

## Selected sequence-only checkpoint

**Saved artifact:** `models/lstm_168h.pt` (PyTorch `state_dict` checkpoint with model and training configuration). The checkpoint was saved from `layer_models[(1, 123)]` and reload-verified by matching sample predictions.

| Attribute | Saved value |
|---|---|
| Sequence length | 168 hourly readings |
| Input channels | 1 (`target_kw`) |
| Hidden units | 64 |
| LSTM layers | 1 |
| Adam learning rate | 0.001 |
| Batch size | 64 |
| Gradient clipping | `max_grad_norm=1.0` |
| Early stopping patience | 7 epochs |
| Selected seed | 123 |
| Best epoch for selected run | 20 |
| Selected run's validation MSE (scaled) | 0.29996 |
| Selected run's validation RMSE | **0.528497 kW** |

The checkpoint also preserves the train-fitted scaler's mean and scale. **Selecting the best run by its validation score introduces selection optimism**: when reporting stability, cite the three-seed mean **0.531873 kW**, rather than presenting 0.528497 kW as the expected performance of this configuration.

### Loading considerations

- Reconstruct the matching `EnergyLSTM(input_size=1, hidden_size=64, num_layers=1)` class before loading the saved `state_dict`.
- Apply the **training-fitted scaling** (not a separately fitted validation/test scaler) to the previous 168 hourly readings.
- Only use samples with the proper chronological alignment and complete input history, unless a separately evaluated missing-data method is added.
- Run inference in `eval()` mode under `torch.no_grad()` and inverse-transform predictions to kW.
- Keep trusted model artifacts and avoid loading untrusted serialized data.

## Findings and limitations

1. **Longer context appears promising.** E00 → E01 showed an improvement on matched validation timestamps; E02 had the lowest raw validation scores among the original lookback experiments. However, E02 trained and validated on fewer complete-case windows, and a full three-way matched comparison result was not recorded.
2. **Model initialization matters.** Small single-run improvements when changing hidden size were not stable across three random seeds.
3. **Clipping helped on average.** Mean RMSE fell from ~0.5373 to ~0.5319 kW for the 64-unit, single-layer architecture across three seeds. Its mechanism remains unverified without gradient-norm logging.
4. **Deeper was not clearly better.** Two layers increased parameter count sharply for a very small mean-RMSE advantage.
5. **Peak forecasting remains difficult.** Example time-series plots still showed underprediction of some abrupt demand spikes, even though the LSTM followed broad daily patterns. No quantitative LSTM peak-only analysis has yet been reported here.
6. **Do not compare unmatched metrics as a definitive model ranking.** The original XGBoost/RF/Ridge validations and the various LSTM windows have differing feature availability and eligible timestamps. A fair head-to-head comparison requires matched timestamps and a consistent evaluation definition.
7. **Held-out 2010 remains untouched for the LSTM.** Continue feature engineering and architecture decisions on training/2009 validation only; reserve 2010 for final evaluation.
8. **Repeated validation experimentation can bias model selection.** E00–E07 involved many decisions based on 2009 performance. The checkpoint is a selected *candidate*, not a proven production model.

## Next experiments

- **Calendar-feature LSTM:** Add time-of-day/day-of-week cyclical features while holding the 168-hour, 64-unit, one-layer architecture and training settings constant. Expand `input_size` accordingly and train a fresh model; the sequence-only checkpoint remains unchanged.
- **Matched validation benchmark:** Align LSTM predictions to the existing tabular ML models' eligible 2009 timestamps, report MAE/RMSE and hourly/peak diagnostics with coverage counts.
- **Training-code cleanup:** Consider relocating model architecture and sequence generation to reusable source modules. Preserve training configurations and model metadata with each artifact.
- **Eventually:** Evaluate the selected deep-learning approach once on the untouched 2010 test interval. Future GRU/TCN/other architecture experiments should not tune on that held-out set.

---

## E09 — Peak-Demand Evaluation Findings

The selected E07 LSTM was evaluated on 2009 validation data using a peak-demand threshold of **3.045 kW**, calculated from the 95th percentile of training demand.

- **Peak MAE:** 1.3153 kW
- **Peak precision:** 56.14%
- **Peak recall:** 18.82%
- **Peak F1:** 0.2819
- **Peak underprediction:** 95.88%

Of 170 actual peak hours, the model detected approximately 32 and missed 138.

**Key finding:** Although the LSTM achieves an overall RMSE of 0.5285 kW, it substantially underpredicts high-demand periods. Overall regression metrics alone do not capture this weakness.

**Next:** Compare LSTM and XGBoost on identical 2009 validation timestamps with consistent evaluation metrics.

---


## E10 — LSTM vs. XGBoost (2009 Validation)

**Objective:** Compare the selected sequence-only LSTM and XGBoost using identical validation timestamps.

**Evaluation:** 5,913 shared hourly observations from 2009. Both models were evaluated against actual consumption using the same forecasting metrics and the training-derived peak threshold of 3.045 kW.

| Metric | LSTM | XGBoost |
|---|---:|---:|
| MAE (kW) | 0.3682 | 0.3526 |
| RMSE (kW) | 0.5285 | 0.5106 |
| R² | 0.5960 | 0.6228 |
| WAPE (%) | 34.38 | 32.93 |
| Bias (kW) | +0.0253 | +0.0323 |
| Peak MAE (kW) | 1.3153 | 1.1964 |
| Peak Precision | 0.5614 | 0.5000 |
| Peak Recall | 0.1882 | 0.2294 |
| Peak F1 | 0.2819 | 0.3145 |
| Peak Underprediction (%) | 95.88 | 93.53 |

### Findings

1. XGBoost outperformed the LSTM on overall MAE, RMSE, R², and WAPE.
2. XGBoost achieved approximately 3.4% lower RMSE and 9.0% lower peak MAE.
3. Both models substantially underestimated peak electricity demand.
4. LSTM achieved higher peak precision, but XGBoost detected more actual peaks.
5. The sequence-only LSTM remains a useful deep-learning baseline, but the results do not justify replacing XGBoost with it.

### Limitations

- Findings reflect the 2009 validation period, not final 2010 test performance.
- Both models were evaluated on the 5,913 timestamps eligible for LSTM evaluation.
- The comparison is conditional on verifying that XGBoost was fitted using only pre-2009 training observations.
- The LSTM used only historical demand, while XGBoost used engineered features, so this is a comparison of forecasting pipelines rather than equivalent input representations.

**Next:** Freeze model configurations and perform the final held-out 2010 comparison without further tuning on test results.

