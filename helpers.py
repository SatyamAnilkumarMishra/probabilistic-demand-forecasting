"""Shared utilities for DemandBand probabilistic demand forecasting notebooks."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED: int = 42
QUANTILES: List[float] = [round(0.1 * i, 1) for i in range(1, 10)]

FEATURE_COLS: List[str] = [
    "item_code",
    "dept_code",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_8",
    "lag_52",
    "roll_mean_4",
    "roll_std_4",
    "roll_mean_8",
    "roll_std_8",
    "roll_mean_13",
    "roll_std_13",
    "ewma_4",
    "ewma_13",
    "trend_4_13",
    "lag_1_vs_52",
    "zero_rate_4w",
    "zero_rate_13w",
    "price_origin",
    "price_rel_change_8w",
    "price_discount_52w",
    "snap_ca_days",
    "n_events",
    "has_event",
    "month",
    "week_of_year",
]

CAT_FEATURES: List[str] = ["item_code", "dept_code"]


def set_seeds(seed: int = SEED, include_tf: bool = False) -> None:
    """Fix random seeds for reproducibility across numpy, python, and optionally tensorflow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if include_tf:
        import tensorflow as tf

        tf.random.set_seed(seed)


def get_data_dir(env: str = "auto") -> Path:
    """Resolve the M5 dataset directory for local or Kaggle execution."""
    kaggle_dir = Path("/kaggle/input/m5-forecasting-accuracy")
    if env == "kaggle" or (env == "auto" and kaggle_dir.exists()):
        return kaggle_dir

    candidates = [
        Path("dataset"),
        Path("data/raw"),
        Path("../dataset"),
        Path("../data/raw"),
        Path("D:/probabilistic-demand-forecasting/dataset"),
    ]
    for path in candidates:
        if (path / "sales_train_evaluation.csv").exists():
            return path
    raise FileNotFoundError(
        "Could not locate M5 CSV files in dataset/, data/raw/, or /kaggle/input/m5-forecasting-accuracy/."
    )


def load_subset_data(
    data_dir: Path,
    store_id: str = "CA_1",
    cat_id: str = "FOODS",
    top_n: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load M5 raw files, filter to store/category/top-N items BEFORE melting, and enforce compact dtypes."""
    sales_path = data_dir / "sales_train_evaluation.csv"
    cal_path = data_dir / "calendar.csv"
    price_path = data_dir / "sell_prices.csv"

    sales_wide = pd.read_csv(sales_path)
    mask = (sales_wide["store_id"] == store_id) & (sales_wide["cat_id"] == cat_id)
    sales_sub = sales_wide.loc[mask].copy()

    d_cols = [c for c in sales_sub.columns if c.startswith("d_")]
    sales_sub["total_units"] = sales_sub[d_cols].sum(axis=1)
    sales_sub = (
        sales_sub.sort_values("total_units", ascending=False)
        .head(top_n)
        .drop(columns=["total_units"])
        .reset_index(drop=True)
    )
    top_items = set(sales_sub["item_id"].tolist())

    daily = sales_sub.melt(
        id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        value_vars=d_cols,
        var_name="d",
        value_name="sales",
    )
    daily["sales"] = daily["sales"].astype(np.int16)

    calendar = pd.read_csv(cal_path)
    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar["wm_yr_wk"] = calendar["wm_yr_wk"].astype(np.int32)
    calendar["wday"] = calendar["wday"].astype(np.int8)
    calendar["month"] = calendar["month"].astype(np.int8)
    calendar["year"] = calendar["year"].astype(np.int16)
    for col in ["snap_CA", "snap_TX", "snap_WI"]:
        calendar[col] = calendar[col].astype(np.int8)

    daily = daily.merge(
        calendar[
            [
                "d",
                "date",
                "wm_yr_wk",
                "weekday",
                "wday",
                "month",
                "year",
                "event_name_1",
                "event_type_1",
                "event_name_2",
                "event_type_2",
                "snap_CA",
            ]
        ],
        on="d",
        how="left",
    )

    prices = pd.read_csv(price_path)
    prices = prices.loc[
        (prices["store_id"] == store_id) & (prices["item_id"].isin(top_items))
    ].copy()
    prices["wm_yr_wk"] = prices["wm_yr_wk"].astype(np.int32)
    prices["sell_price"] = prices["sell_price"].astype(np.float32)

    daily = daily.merge(
        prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id", "weekday", "event_name_1", "event_type_1"]:
        daily[col] = daily[col].astype("category")

    return daily, calendar, prices


def build_weekly_panel(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily M5 records to complete 7-day M5 weeks (wm_yr_wk, Saturday start)."""
    df = daily_df.copy()
    df["is_zero"] = (df["sales"] == 0).astype(np.int8)
    df["has_evt_day"] = df["event_name_1"].notna().astype(np.int8)

    weekly = (
        df.groupby(["item_id", "wm_yr_wk"], observed=True, as_index=False)
        .agg(
            n_days=("sales", "size"),
            dept_id=("dept_id", "first"),
            weekly_sales=("sales", "sum"),
            zero_days=("is_zero", "sum"),
            sell_price=("sell_price", "mean"),
            snap_ca_days=("snap_CA", "sum"),
            n_events=("has_evt_day", "sum"),
            month=("month", "first"),
            week_start=("date", "min"),
        )
    )
    weekly = weekly.loc[weekly["n_days"] == 7].copy()
    weekly = weekly.sort_values(["item_id", "wm_yr_wk"]).reset_index(drop=True)

    weekly["weekly_sales"] = weekly["weekly_sales"].astype(np.float32)
    weekly["zero_rate_week"] = (weekly["zero_days"] / 7.0).astype(np.float32)
    weekly["has_event"] = (weekly["n_events"] > 0).astype(np.int8)
    weekly["week_of_year"] = weekly["week_start"].dt.isocalendar().week.astype(np.int16)
    weekly["month"] = weekly["month"].astype(np.int8)
    weekly["snap_ca_days"] = weekly["snap_ca_days"].astype(np.int8)
    weekly["n_events"] = weekly["n_events"].astype(np.int8)
    weekly["week_idx"] = weekly.groupby("item_id", observed=True).cumcount().astype(np.int16)

    return weekly


def build_feature_table(weekly_df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Create leakage-safe features at the forecast origin (end of week t-1) to predict week t."""
    df = weekly_df.sort_values(["item_id", "wm_yr_wk"]).copy()
    df["item_code"] = df["item_id"].cat.codes.astype(np.int16)
    df["dept_code"] = df["dept_id"].astype("category").cat.codes.astype(np.int8)
    g = df.groupby("item_id", observed=True)

    for lag in [1, 2, 3, 4, 8, 52]:
        df[f"lag_{lag}"] = g["weekly_sales"].shift(lag).astype(np.float32)

    s_sales = g["weekly_sales"].shift(1)
    for win in [4, 8, 13]:
        df[f"roll_mean_{win}"] = (
            s_sales.groupby(df["item_id"], observed=True)
            .rolling(win, min_periods=win)
            .mean()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )
        df[f"roll_std_{win}"] = (
            s_sales.groupby(df["item_id"], observed=True)
            .rolling(win, min_periods=win)
            .std()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )

    for span in [4, 13]:
        df[f"ewma_{span}"] = (
            s_sales.groupby(df["item_id"], observed=True)
            .transform(lambda s: s.ewm(span=span, adjust=False).mean())
            .astype(np.float32)
        )

    df["trend_4_13"] = ((df["roll_mean_4"] + 1e-3) / (df["roll_mean_13"] + 1e-3)).astype(np.float32)
    df["lag_1_vs_52"] = ((df["lag_1"] + 1.0) / (df["lag_52"] + 1.0)).astype(np.float32)

    s_zero = g["zero_rate_week"].shift(1)
    for win in [4, 13]:
        df[f"zero_rate_{win}w"] = (
            s_zero.groupby(df["item_id"], observed=True)
            .rolling(win, min_periods=win)
            .mean()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )

    # Price at origin (week t-1), 8-week relative change, and 52-week peak discount
    df["sell_price_ffill"] = g["sell_price"].ffill().bfill().astype(np.float32)
    df["price_origin"] = g["sell_price_ffill"].shift(1).astype(np.float32)
    price_roll8 = (
        df.groupby("item_id", observed=True)["price_origin"]
        .rolling(8, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype(np.float32)
    )
    price_roll52_max = (
        df.groupby("item_id", observed=True)["price_origin"]
        .rolling(52, min_periods=1)
        .max()
        .reset_index(level=0, drop=True)
        .astype(np.float32)
    )
    df["price_rel_change_8w"] = (
        (df["price_origin"] - price_roll8) / (price_roll8 + 1e-6)
    ).astype(np.float32)
    df["price_discount_52w"] = (
        (price_roll52_max - df["price_origin"]) / (price_roll52_max + 1e-6)
    ).astype(np.float32)

    if dropna:
        df = df.dropna(subset=FEATURE_COLS + ["weekly_sales"])
    return df.sort_values(["wm_yr_wk", "item_id"]).reset_index(drop=True)


def classify_demand_sbc(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Syntetos-Boylan-Croston ADI and CV2 per item on daily sales."""
    rows = []
    for item_id, grp in daily_df.groupby("item_id", observed=True):
        s = grp["sales"].to_numpy(dtype=np.float64)
        nz = s[s > 0]
        n_total = len(s)
        n_nz = len(nz)
        adi = n_total / max(n_nz, 1)
        if n_nz > 1 and nz.mean() > 0:
            cv2 = (nz.std(ddof=1) / nz.mean()) ** 2
        else:
            cv2 = 0.0
        if adi < 1.32 and cv2 < 0.49:
            dtype = "Smooth"
        elif adi >= 1.32 and cv2 < 0.49:
            dtype = "Intermittent"
        elif adi < 1.32 and cv2 >= 0.49:
            dtype = "Erratic"
        else:
            dtype = "Lumpy"
        rows.append({"item_id": item_id, "adi": adi, "cv2": cv2, "demand_type": dtype})
    return pd.DataFrame(rows)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute mean pinball (quantile) loss for quantile q."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute symmetric Mean Absolute Percentage Error (0-200%)."""
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(
        np.abs(y_true - y_pred),
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    return float(200.0 * np.mean(ratio))


def compute_in_sample_naive_scale(train_df: pd.DataFrame) -> float:
    """Compute global in-sample 1-step naive MAE scale for MASE without touching test data."""
    diffs = (
        train_df.sort_values(["item_id", "wm_yr_wk"])
        .groupby("item_id", observed=True)["weekly_sales"]
        .diff()
        .abs()
        .dropna()
    )
    return float(diffs.mean())


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> float:
    """Compute Mean Absolute Scaled Error using in-sample naive MAE scale."""
    return float(np.mean(np.abs(y_true - y_pred)) / max(scale, 1e-8))


def interval_coverage(y_true: np.ndarray, p_low: np.ndarray, p_high: np.ndarray) -> float:
    """Compute empirical coverage of [p_low, p_high] prediction interval."""
    return float(np.mean((y_true >= p_low) & (y_true <= p_high)))


def fix_quantile_crossing(preds: np.ndarray) -> np.ndarray:
    """Sort quantile predictions per row and clip negative values at 0."""
    return np.maximum(0.0, np.sort(preds, axis=1))


def train_lgbm_quantiles(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
    params: Optional[Dict] = None,
    seed: int = SEED,
    val_frac: float = 0.05,
) -> Dict[float, lgb.LGBMRegressor]:
    """Train one LightGBM quantile regressor per quantile level with temporal validation early stopping."""
    base_params = {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        base_params.update(params)

    cat_cols = [c for c in CAT_FEATURES if c in X_train.columns]
    n_val = max(1, int(len(X_train) * val_frac))
    use_es = len(X_train) > 500 and n_val >= 50
    if use_es:
        X_tr, X_va = X_train.iloc[:-n_val], X_train.iloc[-n_val:]
        y_tr, y_va = y_train[:-n_val], y_train[-n_val:]
    else:
        X_tr, y_tr = X_train, y_train

    models: Dict[float, lgb.LGBMRegressor] = {}
    for q in quantiles:
        model = lgb.LGBMRegressor(objective="quantile", alpha=q, **base_params)
        if use_es:
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                categorical_feature=cat_cols if cat_cols else "auto",
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
        else:
            model.fit(
                X_tr,
                y_tr,
                categorical_feature=cat_cols if cat_cols else "auto",
            )
        models[q] = model
    return models


def predict_lgbm_quantiles(
    models: Dict[float, lgb.LGBMRegressor],
    X: pd.DataFrame,
    quantiles: Sequence[float] = QUANTILES,
) -> np.ndarray:
    """Predict quantile grid and fix any quantile crossing."""
    preds = np.column_stack([models[q].predict(X) for q in quantiles])
    return fix_quantile_crossing(preds)


def compute_critical_ratio(c_under: float = 0.30, c_over: float = 0.10) -> float:
    """Compute newsvendor critical ratio c_under / (c_under + c_over)."""
    return float(c_under / (c_under + c_over))


def select_quantile_for_cr(cr: float, quantiles: Sequence[float] = QUANTILES) -> float:
    """Clip critical ratio to [0.1, 0.9] and return nearest grid quantile."""
    clipped = float(np.clip(cr, min(quantiles), max(quantiles)))
    idx = int(np.argmin(np.abs(np.array(quantiles) - clipped)))
    return float(quantiles[idx])


def evaluate_order_cost(
    y_true: np.ndarray,
    order_qty: np.ndarray,
    price: np.ndarray,
    c_under_pct: float = 0.30,
    c_over_pct: float = 0.10,
) -> Dict[str, float]:
    """Compute total, underage, and overage costs for an order policy."""
    y_true = np.asarray(y_true, dtype=np.float64)
    order_qty = np.maximum(0.0, np.asarray(order_qty, dtype=np.float64))
    price = np.asarray(price, dtype=np.float64)

    under_units = np.maximum(0.0, y_true - order_qty)
    over_units = np.maximum(0.0, order_qty - y_true)
    under_cost = float(np.sum(under_units * price * c_under_pct))
    over_cost = float(np.sum(over_units * price * c_over_pct))
    total_cost = under_cost + over_cost
    sold_units = float(np.sum(np.minimum(y_true, order_qty)))
    total_demand = float(np.sum(y_true))
    fill_rate = sold_units / max(total_demand, 1e-8)

    return {
        "total_cost": total_cost,
        "underage_cost": under_cost,
        "overage_cost": over_cost,
        "stockout_units": float(np.sum(under_units)),
        "waste_units": float(np.sum(over_units)),
        "fill_rate": fill_rate,
    }
