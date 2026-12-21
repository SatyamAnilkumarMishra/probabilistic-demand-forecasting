# DemandBand System Architecture

This document describes the technical architecture, data flow, leakage boundaries, modeling pipeline, and decision-layer design of **DemandBand**.

---

## 1. Architectural Overview

DemandBand is structured as a two-stage pipeline that decouples **probabilistic demand estimation** from **inventory order optimization**:

```text
+-------------------------------------------------------------------------+
| Stage 1: Data Ingestion & Temporal Aggregation                          |
|   Raw M5 CSVs -> Pre-melt Filter (CA_1, FOODS, Top 200) -> Melt ->      |
|   Complete 7-Day M5 Weeks (wm_yr_wk, Saturday start)                    |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 2: Origin-Safe Feature Store                                      |
|   Strict Origin Cutoff (end of week t-1)                                |
|   - Lagged / Rolling / EWMA demand & zero-rate stats (shifted >= 1 wk)  |
|   - Origin price & 52-week discount signals (shifted >= 1 wk)           |
|   - Known target-week calendar flags (SNAP CA, events, month, week)     |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 3: Probabilistic Forecasting & Crossing Correction                |
|   - LightGBM Quantile Grid: 9 independent models (q = 0.1 .. 0.9)       |
|   - Keras Multi-Quantile MLP: 1 shared network, 9-head summed pinball   |
|   - Post-processing: row-wise sort + non-negativity clip                |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 4: Evaluation & Newsvendor Decision Layer                         |
|   - Rolling-Origin Backtest (12 origins, expanding window, retrain / 4) |
|   - Calibration & SBC demand-type slicing (Smooth/Lumpy/Intermittent/   |
|     Erratic)                                                            |
|   - Critical Ratio: c_under / (c_under + c_over) -> Order Quantile      |
+-------------------------------------------------------------------------+
```

---

## 2. Data Ingestion and Memory Design

Wide-format retail datasets (`d_1` through `d_1941`) expand rapidly when melted to long format. To keep memory bounded (`87.97 MB` for the daily panel) and maintain fast iteration:

1. **Pre-melt Filtering:** `sales_train_evaluation.csv` is filtered to `store_id == "CA_1"` and `cat_id == "FOODS"`, and ranked by total historical unit sales to select the top `200` items *before* calling `melt()`.
2. **Compact Dtypes:**
   - `sales`: `int16`
   - `sell_price`, `weekly_sales`, rolling/lag features: `float32`
   - `wm_yr_wk`: `int32`
   - `wday`, `month`, `snap_CA`, `dept_code`, `has_event`: `int8`
   - `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `weekday`, `event_name_1`, `event_type_1`: `category`
3. **Weekly Alignment:** Daily observations are grouped by `(item_id, wm_yr_wk)` (Saturday-start Walmart fiscal weeks). Incomplete boundary weeks (`n_days != 7`) are dropped, leaving `277` complete 7-day weeks per item (`55,400` item-weeks total).

---

## 3. Leakage Boundary and Feature Contract

Every feature vector predicting target week `t` is restricted to information observable at the **forecast origin** (end of week `t - 1`), plus deterministic calendar attributes of week `t`:

| Feature Group | Columns | Origin Constraint |
| :--- | :--- | :--- |
| Identifiers | `item_code`, `dept_code` | Static SKU/department metadata (native LightGBM categoricals) |
| Demand Lags | `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`, `lag_52` | Shifted by `>= 1` week |
| Rolling & EWMA Stats | `roll_mean_{4,8,13}`, `roll_std_{4,8,13}`, `ewma_4`, `ewma_13`, `trend_4_13`, `lag_1_vs_52` | Computed on `weekly_sales.shift(1)` |
| Intermittency | `zero_rate_4w`, `zero_rate_13w` | Computed on `zero_rate_week.shift(1)` |
| Price Signals | `price_origin`, `price_rel_change_8w`, `price_discount_52w` | Forward/back-filled price shifted by `1` week |
| Target-Week Calendar | `snap_ca_days`, `n_events`, `has_event`, `month`, `week_of_year` | Known ahead of time for week `t` |

Rows missing initial lookback history (primarily `lag_52`) are dropped before modeling, leaving `45,000` feature-complete item-week rows.

---

## 4. Forecasting Components

### 4.1 Baselines
Three deterministic benchmarks establish reference point accuracy:
- **Seasonal Naive:** `lag_52` (same week one year prior)
- **Last-Week Naive:** `lag_1`
- **4-Week Moving Average:** `roll_mean_4`

### 4.2 LightGBM Quantile Grid
Nine independent `LGBMRegressor` models are trained with `objective="quantile"` across `alpha in {0.1, 0.2, ..., 0.9}`.
- **Categorical handling:** `item_code` and `dept_code` are passed explicitly via `categorical_feature`.
- **Regularization & Stopping:** `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`, with early stopping (`stopping_rounds=40`) against the trailing `5%` of the training window.
- **Quantile Crossing Correction:** Because independent quantile regressors are not jointly constrained, raw predictions can violate monotonicity (`q_low > q_high`). Every prediction matrix `(N, 9)` is sorted along `axis=1` and clipped at `0.0`.

### 4.3 Keras Multi-Quantile MLP
A compact feed-forward network (`Input(28) -> Dense(64, relu) -> Dropout(0.1) -> Dense(32, relu) -> Dense(9, linear)`) outputs all 9 quantiles simultaneously.
- **Loss Function:** Summed pinball loss across the 9 quantile heads.
- **Scaling & Validation:** Inputs are standardized with `StandardScaler` fit strictly on the training split; `EarlyStopping(monitor="val_loss", patience=4)` monitors the trailing `6` weeks of the training window.
- **Post-processing:** Shares the same row-wise sort and non-negativity clip as LightGBM.

---

## 5. Backtesting, Scaling, and Calibration Design

### 5.1 Rolling-Origin Protocol
Evaluation uses an expanding-window backtest over the final `12` weeks (`wm_yr_wk` `11605` to `11616`, `2,400` item-week predictions):
- At each origin `k`, the model predicts week `k` (`1`-step ahead).
- Both LightGBM and Keras are retrained every `4` origins (origins `1`, `5`, and `9`) on all rows strictly preceding the origin week.
- No random train/test splits are used anywhere in the pipeline.

### 5.2 Metrics and Demand-Type Slicing
- **MASE:** Median (`p50`) MAE divided by the global in-sample 1-step naive MAE (`17.2230`) computed strictly on pre-backtest training data.
- **sMAPE:** Symmetric MAPE (`0-200%`) with safe zero-denominator handling.
- **Pinball Loss:** Evaluated individually at each quantile `q in {0.1, ..., 0.9}` and averaged across the grid.
- **Interval Coverage:** Empirical `P(p10 <= y <= p90)` compared against the nominal `80%` target, both globally and segmented by Syntetos-Boylan-Croston (`ADI = 1.32`, `CV^2 = 0.49`) demand classes (`Smooth`, `Lumpy`, `Intermittent`, `Erratic`).

---

## 6. Newsvendor Decision Layer

The decision layer translates a predicted quantile grid into an order quantity `Q*` given unit underage cost `c_under` and unit overage cost `c_over` (expressed as configurable fractions of `price_origin`):

```text
critical_ratio = c_under / (c_under + c_over)
target_q       = argmin_{q in {0.1..0.9}} |q - clip(critical_ratio, 0.1, 0.9)|
order_qty      = max(0, q_hat[target_q])
```

Simulated policy cost over the backtest replay is evaluated as:

```text
underage_cost = sum(max(0, y_true - order_qty) * price_origin * c_under)
overage_cost  = sum(max(0, order_qty - y_true) * price_origin * c_over)
total_cost    = underage_cost + overage_cost
```

Default cost parameters (`c_under = 0.30`, `c_over = 0.10`) are illustrative assumptions and are parameterized for override and sensitivity analysis across ratios `1:1` through `8:1`.

---

## 7. Execution Environments

- **Shared Module (`helpers.py`):** Centralizes data loading, weekly aggregation, feature construction, metric computation, LightGBM quantile training, and cost evaluation for notebooks `00` through `05`.
- **Standalone Summary (`06_results_summary.ipynb`):** Inlines all required logic so it executes offline in Kaggle kernels with only the M5 Forecasting - Accuracy input dataset attached (`/kaggle/input/m5-forecasting-accuracy/`).
- **Reproducibility:** Global seeds (`SEED = 42`) are fixed across `PYTHONHASHSEED`, Python `random`, `numpy`, LightGBM `random_state`, and `tensorflow.random.set_seed`.
