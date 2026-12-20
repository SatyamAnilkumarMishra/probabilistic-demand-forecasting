# DemandBand: Probabilistic Demand Forecasting and Cost-Based Ordering

DemandBand is an end-to-end probabilistic demand forecasting and inventory decision pipeline built on the Walmart M5 Forecasting - Accuracy dataset. Rather than stopping at a single point estimate, the project forecasts a 9-quantile weekly demand distribution (`p10` through `p90`) and converts that distribution into an order quantity using the newsvendor critical ratio under asymmetric stockout and holding costs.

## Motivation

Standard point forecasts (mean or median) implicitly treat under-forecasting and over-forecasting as equally costly. In retail inventory operations, stockouts (lost margin, customer churn) and overstock (holding, spoilage) rarely have symmetric unit costs. DemandBand separates the problem into two stages:

1. **Probabilistic Forecasting:** Estimate the conditional distribution of next-week unit demand per SKU using quantile regression (`0.1, 0.2, ..., 0.9`) evaluated on a leakage-free rolling-origin backtest.
2. **Cost-Based Decision Layer:** Map assumed underage (`c_under`) and overage (`c_over`) unit cost ratios to a target service quantile via the newsvendor critical ratio `c_under / (c_under + c_over)`, selecting the corresponding order quantity from the predicted quantile grid.

---

## Repository Structure

```text
probabilistic-demand-forecasting/
├── helpers.py                                  # Shared data loading, feature engineering, metrics, and cost logic
├── requirements.txt                            # Pinned Python dependencies
├── .gitignore                                  # Excludes raw M5 CSVs, virtual environments, and caches
└── notebooks/
    ├── 00_data_overview.ipynb                  # Subsetting, weekly aggregation, seasonality, SNAP/events, SBC split
    ├── 01_baselines_and_features.ipynb         # Baselines, 28 origin-safe features, and target-leakage demonstration
    ├── 02_lightgbm_quantile.ipynb              # LightGBM 0.1-0.9 quantile grid, crossing fix, feature importance
    ├── 03_keras_quantile_comparison.ipynb      # Keras multi-quantile MLP vs. LightGBM on identical splits
    ├── 04_backtest_and_calibration.ipynb       # 12-origin expanding-window backtest, calibration, SBC coverage
    ├── 05_decision_layer_and_cost.ipynb        # Newsvendor policy replay and 1:1 to 8:1 cost sensitivity
    └── 06_results_summary.ipynb                # Self-contained Kaggle-ready summary (runs offline with M5 input)
```

---

## Dataset Scope and Data Policy

- **Source:** M5 Forecasting - Accuracy (Walmart, University of Nicosia MOFC).
- **Subset:** `store_id = CA_1`, `cat_id = FOODS`, top 200 items ranked by total historical units sold.
- **Memory Discipline:** Filtering to `CA_1`, `FOODS`, and the top 200 items is performed **before** melting the wide `d_1..d_1941` columns into long format, with compact dtypes (`int16`, `float32`, `category`), yielding `388,200` daily rows (`87.97 MB`).
- **Target:** Weekly demand per item, defined as the sum of daily unit sales over complete 7-day M5 weeks (`wm_yr_wk`, Saturday start), producing `55,400` item-weeks (`277` complete weeks per item).
- **Data Policy:** Raw M5 CSV files (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) are excluded via `.gitignore` and are never committed or re-uploaded.

### Demand Pattern Breakdown (Syntetos-Boylan-Croston)

Classifying the 200 items on daily sales using Average Inter-Demand Interval (`ADI = 1.32`) and Squared Coefficient of Variation (`CV^2 = 0.49`) yields:

| Demand Type | Item Count |
| :--- | :---: |
| Smooth | 79 |
| Lumpy | 48 |
| Intermittent | 43 |
| Erratic | 30 |

---

## Feature Engineering and Leakage Prevention

Every feature in `FEATURE_COLS` (28 features total) is computed strictly from information available at the forecast origin (end of week `t - 1`) plus known calendar attributes for the target week `t`:

- **Identifiers (native LightGBM categorical):** `item_code`, `dept_code`
- **Weekly Demand Lags:** `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`, `lag_52`
- **Rolling & Exponentially Weighted Stats (shifted by 1 week):** `roll_mean_{4,8,13}`, `roll_std_{4,8,13}`, `ewma_4`, `ewma_13`, `trend_4_13`, `lag_1_vs_52`
- **Intermittency History (shifted by 1 week):** `zero_rate_4w`, `zero_rate_13w`
- **Price Signals (origin week `t - 1`):** `price_origin`, `price_rel_change_8w`, `price_discount_52w`
- **Known Target-Week Calendar:** `snap_ca_days`, `n_events`, `has_event`, `month`, `week_of_year`

`01_baselines_and_features.ipynb` includes an explicit diagnostic showing how introducing a single target-week feature (`zero_rate_week`) artificially drops holdout `MASE` from `0.6782` to `0.5690`, and verifies that the leaky column is excluded from all modeling pipelines.

---

## Modeling and Evaluation Methodology

- **Baselines:** Seasonal-naive (`lag_52`), last-week naive (`lag_1`), and 4-week moving average (`roll_mean_4`).
- **LightGBM Quantile Grid:** Nine separate `LGBMRegressor(objective="quantile", alpha=q)` models for `q in {0.1, ..., 0.9}` with `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`, native categorical handling, and early stopping (`stopping_rounds=40`) on the trailing 5% of the training window. Row-wise quantile crossing (observed on `24.21%` of raw holdout predictions in `02_lightgbm_quantile.ipynb`) is resolved to `0.00%` by sorting predictions per row and clipping at `0`.
- **Keras Multi-Quantile MLP:** A 2-hidden-layer Dense network (`64 -> 32 -> 9`, ReLU, 0.1 dropout) trained with `StandardScaler` fit strictly on training data, minimizing summed pinball loss across all 9 quantiles with early stopping on a trailing temporal validation window.
- **Backtest Protocol:** Expanding-window rolling-origin backtest across the final `12` weeks (`wm_yr_wk` `11605` to `11616`, `2,400` item-week predictions), forecasting 1 week ahead at each origin and retraining both LightGBM and Keras every `4` origins (origins 1, 5, and 9).
- **MASE Scaling:** Computed against the global in-sample 1-step naive MAE (`17.2230`) on the pre-backtest training period without touching test data.

---

## Results

### 1. Rolling-Origin Backtest (`04_backtest_and_calibration.ipynb`)

| Model | MASE | sMAPE (%) | Mean Pinball Loss | p10-p90 Coverage (%) |
| :--- | :---: | :---: | :---: | :---: |
| Seasonal Naive (`lag_52`) | 1.6724 | 67.74 | — | — |
| Last-Week Naive (`lag_1`) | 0.7623 | 31.57 | — | — |
| 4-Week Moving Avg | 0.7412 | 32.59 | — | — |
| **LightGBM Quantile** | **0.6836** | 39.86 | **4.6909** | **80.92** |
| Keras Multi-Quantile | 0.6914 | 40.07 | 4.7373 | 84.25 |

- **Point Accuracy:** LightGBM reduces `MASE` by **59.1%** relative to seasonal-naive (`1.6724` -> `0.6836`) and **7.8%** relative to the 4-week moving average (`0.7412` -> `0.6836`). Note that `sMAPE` is higher for ML models than `lag_1` on intermittent SKUs because predicting a small positive value when actual sales are `0` incurs `200%` `sMAPE`, whereas `lag_1 = 0` incurs `0%`.
- **Probabilistic Comparison:** LightGBM outperforms the Keras MLP on `MASE` (`0.6836` vs. `0.6914`) and `Mean Pinball Loss` (`4.6909` vs. `4.7373`).
- **Interval Calibration by Demand Type (`p10-p90`, 80% target):**
  - Smooth (`948` obs): `81.12%` (LightGBM) / `86.81%` (Keras)
  - Lumpy (`576` obs): `82.12%` (LightGBM) / `81.60%` (Keras)
  - Intermittent (`516` obs): `79.07%` (LightGBM) / `82.75%` (Keras)
  - Erratic (`360` obs): `81.11%` (LightGBM) / `83.89%` (Keras)

### 2. Cost-Based Order Replay (`05_decision_layer_and_cost.ipynb`)

> **Cost Assumption Notice:** Unit underage (`c_under = 30%` of item sell price) and overage (`c_over = 10%` of item sell price) are **assumed illustrative parameters**, not actual retailer accounting costs. Both are configurable in `05_decision_layer_and_cost.ipynb` and `helpers.py`.

Under the default 3:1 cost ratio (`critical_ratio = 0.750`, mapped to nearest grid quantile `p70` via `select_quantile_for_cr`):

| Ordering Policy | Total Cost ($) | Underage Cost ($) | Overage Cost ($) | Fill Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| Order Last-Week Actual (`lag_1`) | 14,036.55 | 10,845.69 | 3,190.86 | 86.75 |
| Order Median Forecast (`p50`) | 12,577.04 | 9,640.45 | 2,936.59 | 88.49 |
| **Order Recommended Quantile (`p70`)** | **10,366.73** | **5,009.36** | **5,357.36** | **93.93** |

Ordering at `p70` reduces simulated total cost by **17.6%** relative to ordering the median forecast (`p50`) and **26.1%** relative to naive last-week ordering, while increasing unit fill rate from `88.49%` to `93.93%`.

### 3. Cost Ratio Sensitivity (`05_decision_layer_and_cost.ipynb`)

| Cost Ratio (`c_under:c_over`) | Critical Ratio | Selected Quantile | Last-Week Cost ($) | p50 Cost ($) | Recommended q Cost ($) | Savings vs. p50 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1:1 | 0.500 | `p50` | 6,806.09 | 6,150.07 | 6,150.07 | 0.00 |
| 2:1 | 0.667 | `p70` | 10,421.32 | 9,363.55 | 8,696.94 | 7.12 |
| 3:1 | 0.750 | `p80` | 14,036.55 | 12,577.04 | 10,843.33 | 13.78 |
| 4:1 | 0.800 | `p80` | 17,651.78 | 15,790.52 | 11,960.39 | 24.26 |
| 8:1 | 0.889 | `p90` | 32,112.70 | 28,644.45 | 15,768.25 | 44.95 |

*(Note: Due to IEEE-754 floating-point representation of `0.75` vs. `0.7` and `0.8`, `select_quantile_for_cr` selects `p70` for exact `0.30 / (0.30 + 0.10)` and `p80` for `0.30 / (0.30 + 0.10)` via `0.10 * 3`.)*

---

## Setup and Reproducibility

### Local Execution

1. Place the M5 raw files (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) in `dataset/` (or `data/raw/`).
2. Create a Python 3.12 virtual environment and install pinned dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

3. Run all notebooks top-to-bottom:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 *.ipynb
```

### Kaggle Execution

`notebooks/06_results_summary.ipynb` is self-contained (inlines helper functions, auto-detects `/kaggle/input/m5-forecasting-accuracy/`, and requires no internet access). Add the M5 Forecasting - Accuracy competition dataset as input and run all cells.

---

## Limitations and Next Steps

- **Assumed Cost Structure:** Cost savings are evaluated under illustrative price-percentage assumptions (`30%` underage, `10%` overage). Production deployment requires SKU-level margin, holding, and spoilage parameters.
- **Subset Scope:** Experiments cover the top 200 `FOODS` items in store `CA_1`. Extending to slow-moving long-tail SKUs across all 10 stores would benefit from hierarchical reconciliation or zero-inflated/Tweedie loss functions.
- **Horizon Extension:** The current pipeline forecasts 1 week ahead (`t - 1 -> t`). Multi-week supplier lead times require direct multi-horizon quantile models or recursive simulation.
- **Continuous Quantile Interpolation:** Interpolating between adjacent grid quantiles (e.g., between `p70` and `p80` at `critical_ratio = 0.75`) would eliminate discrete grid rounding effects.
