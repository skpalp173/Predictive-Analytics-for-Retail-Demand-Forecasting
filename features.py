"""Step 5: Feature engineering for product-level retail demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


BASE_FEATURE_COLUMNS = [
    "day_index",
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_max_7",
    "is_promo",
    "unit_price",
]


FEATURE_DESCRIPTIONS = {
    "day_index": "Days elapsed since start of product history (captures linear trend)",
    "day_of_week": "Day of week (0=Monday .. 6=Sunday)",
    "day_of_month": "Day of month (1..31)",
    "week_of_year": "ISO week number (1..53)",
    "month": "Calendar month (1..12)",
    "is_weekend": "Binary flag for Saturday/Sunday",
    "dow_sin": "Cyclical sine encoding of day of week",
    "dow_cos": "Cyclical cosine encoding of day of week",
    "doy_sin": "Cyclical sine encoding of day of year (annual seasonality)",
    "doy_cos": "Cyclical cosine encoding of day of year (annual seasonality)",
    "lag_1": "Units sold 1 day ago",
    "lag_7": "Units sold 7 days ago (same weekday last week)",
    "lag_14": "Units sold 14 days ago",
    "lag_28": "Units sold 28 days ago",
    "rolling_mean_7": "7-day trailing average units sold (shifted to prevent leakage)",
    "rolling_std_7": "7-day trailing demand volatility (shifted)",
    "rolling_mean_28": "28-day trailing average units sold (shifted)",
    "rolling_max_7": "7-day trailing peak units sold (shifted)",
    "is_promo": "Promotional indicator (0 or 1; assumed 0 on future dates)",
    "unit_price": "Product unit price (last observed price carried forward)",
    "temp_c": "External weather: daily average temperature (°C)",
    "precipitation_mm": "External weather: daily precipitation (mm)",
    "is_holiday": "External calendar: binary public/retail holiday flag",
    "macro_index": "External macroeconomic retail demand index",
}

EXTERNAL_FEATURE_COLUMNS = ("temp_c", "precipitation_mm", "is_holiday", "macro_index")


def compute_calendar_features(dates: pd.Series, start_date: pd.Timestamp) -> pd.DataFrame:
    """Build deterministic calendar and cyclical features for a series of dates."""
    dt = pd.to_datetime(dates)
    day_index = (dt - start_date).dt.days.astype(float)
    dow = dt.dt.day_of_week.astype(float)
    doy = dt.dt.day_of_year.astype(float)

    return pd.DataFrame(
        {
            "day_index": day_index,
            "day_of_week": dow,
            "day_of_month": dt.dt.day.astype(float),
            "week_of_year": dt.dt.isocalendar().week.astype(float).to_numpy(),
            "month": dt.dt.month.astype(float),
            "is_weekend": (dow >= 5).astype(float),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
        },
        index=dates.index,
    )


def build_feature_matrix(
    product_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Create lag, rolling, and calendar features for a single product.

    All lag and rolling features are strictly causal (shifted by >= 1 day)
    so training never leaks target information from day t.
    """
    df = product_df.sort_values("date").reset_index(drop=True).copy()
    start_date = df["date"].min()

    cal_df = compute_calendar_features(df["date"], start_date)
    for col in cal_df.columns:
        df[col] = cal_df[col]

    shifted = df["units_sold"].shift(1)
    df["lag_1"] = df["units_sold"].shift(1)
    df["lag_7"] = df["units_sold"].shift(7)
    df["lag_14"] = df["units_sold"].shift(14)
    df["lag_28"] = df["units_sold"].shift(28)

    df["rolling_mean_7"] = shifted.rolling(window=7, min_periods=1).mean()
    df["rolling_std_7"] = shifted.rolling(window=7, min_periods=1).std().fillna(0.0)
    df["rolling_mean_28"] = shifted.rolling(window=28, min_periods=1).mean()
    df["rolling_max_7"] = shifted.rolling(window=7, min_periods=1).max()

    feature_cols = [c for c in BASE_FEATURE_COLUMNS if c in df.columns]
    for ext_col in EXTERNAL_FEATURE_COLUMNS:
        if ext_col in df.columns and df[ext_col].notna().any():
            df[ext_col] = pd.to_numeric(df[ext_col], errors="coerce").ffill().bfill().fillna(0.0)
            feature_cols.append(ext_col)

    # Drop unit_price if completely missing for this product
    if "unit_price" in feature_cols and df["unit_price"].isna().all():
        feature_cols.remove("unit_price")
    elif "unit_price" in feature_cols:
        df["unit_price"] = df["unit_price"].ffill().bfill().fillna(0.0)

    # Require lag_28 to be populated when history is sufficient; otherwise fall back
    # gracefully for shorter series so small CSVs still work.
    if len(df) >= 60:
        model_df = df.dropna(subset=["lag_28"]).reset_index(drop=True)
    else:
        lag_cols = [c for c in ("lag_1", "lag_7", "lag_14", "lag_28") if c in feature_cols]
        for col in lag_cols:
            df[col] = df[col].bfill().fillna(df["units_sold"].mean())
        df["rolling_mean_7"] = df["rolling_mean_7"].fillna(df["units_sold"].mean())
        df["rolling_mean_28"] = df["rolling_mean_28"].fillna(df["units_sold"].mean())
        df["rolling_max_7"] = df["rolling_max_7"].fillna(df["units_sold"].max())
        model_df = df.iloc[1:].reset_index(drop=True) if len(df) > 5 else df

    return model_df, feature_cols


def build_single_step_features(
    history_values: list[float],
    target_date: pd.Timestamp,
    start_date: pd.Timestamp,
    feature_cols: list[str],
    default_price: float = 0.0,
    external_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Construct one feature row for recursive multi-step forecasting."""
    n = len(history_values)
    lag_1 = history_values[-1] if n >= 1 else 0.0
    lag_7 = history_values[-7] if n >= 7 else lag_1
    lag_14 = history_values[-14] if n >= 14 else lag_7
    lag_28 = history_values[-28] if n >= 28 else lag_14

    recent_7 = history_values[-7:] if n >= 1 else [0.0]
    recent_28 = history_values[-28:] if n >= 1 else [0.0]

    dt = pd.Timestamp(target_date)
    day_index = float((dt - start_date).days)
    dow = float(dt.day_of_week)
    doy = float(dt.day_of_year)

    row = {
        "day_index": day_index,
        "day_of_week": dow,
        "day_of_month": float(dt.day),
        "week_of_year": float(dt.isocalendar().week),
        "month": float(dt.month),
        "is_weekend": float(1 if dow >= 5 else 0),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "lag_1": float(lag_1),
        "lag_7": float(lag_7),
        "lag_14": float(lag_14),
        "lag_28": float(lag_28),
        "rolling_mean_7": float(np.mean(recent_7)),
        "rolling_std_7": float(np.std(recent_7, ddof=1)) if len(recent_7) > 1 else 0.0,
        "rolling_mean_28": float(np.mean(recent_28)),
        "rolling_max_7": float(np.max(recent_7)),
        "is_promo": 0.0,
        "unit_price": float(default_price),
    }
    ext_map = external_values or {}
    for ext_col in EXTERNAL_FEATURE_COLUMNS:
        row[ext_col] = float(ext_map.get(ext_col, 0.0))

    return pd.DataFrame([{col: row[col] for col in feature_cols}])
