"""Step 3 & Step 4: Historical trend analysis and seasonality detection."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


@dataclass
class TrendSummary:
    total_units: float
    avg_daily_units: float
    recent_30d_avg: float
    prior_30d_avg: float
    growth_pct: float
    trend_slope_per_day: float
    trend_direction: str
    history_days: int


@dataclass
class SeasonalitySummary:
    peak_day: str
    trough_day: str
    weekend_lift_pct: float
    peak_month: str
    trough_month: str
    weekly_seasonal_strength: float
    dow_profile: pd.DataFrame
    month_profile: pd.DataFrame
    decomposition: pd.DataFrame


def compute_catalog_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize historical sales, revenue, recent momentum, and latest stock per store/SKU."""
    has_store = "store_id" in df.columns
    group_cols = ["store_id", "product_id"] if has_store else ["product_id"]
    records: list[dict[str, object]] = []
    for keys, grp in df.groupby(group_cols, sort=True):
        if has_store:
            sid, pid = keys
            sname = str(grp["store_name"].iloc[0]) if "store_name" in grp.columns else str(sid)
        else:
            sid, sname, pid = "STORE-DEFAULT", "Default Store", keys

        grp = grp.sort_values("date")
        total_units = float(grp["units_sold"].sum())
        avg_daily = float(grp["units_sold"].mean())
        recent_30 = float(grp.tail(30)["units_sold"].mean())
        prior_30 = float(grp.iloc[-60:-30]["units_sold"].mean()) if len(grp) >= 60 else avg_daily
        momentum_pct = ((recent_30 - prior_30) / prior_30 * 100.0) if prior_30 > 0 else 0.0

        latest_stock = grp["current_stock"].dropna()
        stock_val = float(latest_stock.iloc[-1]) if not latest_stock.empty else np.nan

        latest_price = grp["unit_price"].dropna()
        price_val = float(latest_price.iloc[-1]) if not latest_price.empty else np.nan

        rec: dict[str, object] = {}
        if has_store:
            rec["store_id"] = sid
            rec["store_name"] = sname
        rec.update(
            {
                "product_id": pid,
                "product_name": str(grp["product_name"].iloc[0]),
                "category": str(grp["category"].iloc[0]),
                "history_days": int(len(grp)),
                "total_units": round(total_units, 1),
                "avg_daily_units": round(avg_daily, 2),
                "recent_30d_avg": round(recent_30, 2),
                "momentum_30d_pct": round(momentum_pct, 1),
                "unit_price": round(price_val, 2) if not np.isnan(price_val) else np.nan,
                "current_stock": round(stock_val, 0) if not np.isnan(stock_val) else np.nan,
                "total_revenue": round(float(grp["revenue"].sum()), 2),
            }
        )
        records.append(rec)
    return pd.DataFrame(records)


def compute_trend_series(product_df: pd.DataFrame) -> tuple[pd.DataFrame, TrendSummary]:
    """Compute rolling averages and linear trend for a single product."""
    df = product_df.sort_values("date").copy()
    df["rolling_7d"] = df["units_sold"].rolling(window=7, min_periods=1).mean()
    df["rolling_30d"] = df["units_sold"].rolling(window=30, min_periods=1).mean()

    x = np.arange(len(df), dtype=float)
    y = df["units_sold"].to_numpy(dtype=float)
    if len(df) >= 2 and np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 0.0, float(np.mean(y)) if len(y) else 0.0

    df["linear_trend"] = intercept + slope * x

    mean_y = float(np.mean(y)) if len(y) else 0.0
    relative_slope = (slope * 30.0 / mean_y) if mean_y > 0 else 0.0
    if relative_slope > 0.03:
        direction = "Upward"
    elif relative_slope < -0.03:
        direction = "Downward"
    else:
        direction = "Stable"

    recent_30 = float(df.tail(30)["units_sold"].mean())
    prior_30 = float(df.iloc[-60:-30]["units_sold"].mean()) if len(df) >= 60 else mean_y
    growth_pct = ((recent_30 - prior_30) / prior_30 * 100.0) if prior_30 > 0 else 0.0

    summary = TrendSummary(
        total_units=float(df["units_sold"].sum()),
        avg_daily_units=mean_y,
        recent_30d_avg=recent_30,
        prior_30d_avg=prior_30,
        growth_pct=growth_pct,
        trend_slope_per_day=float(slope),
        trend_direction=direction,
        history_days=len(df),
    )
    return df, summary


def analyze_seasonality(product_df: pd.DataFrame) -> SeasonalitySummary:
    """Detect day-of-week and monthly seasonality patterns plus simple decomposition."""
    df = product_df.sort_values("date").copy()
    overall_mean = float(df["units_sold"].mean())
    denom = overall_mean if overall_mean > 0 else 1.0

    # Day-of-week profile
    df["day_name"] = df["date"].dt.day_name()
    df["dayofweek"] = df["date"].dt.day_of_week
    dow = (
        df.groupby(["dayofweek", "day_name"], as_index=False)["units_sold"]
        .mean()
        .rename(columns={"units_sold": "avg_units"})
        .sort_values("dayofweek")
    )
    dow["seasonal_index"] = dow["avg_units"] / denom

    peak_day = str(dow.loc[dow["avg_units"].idxmax(), "day_name"]) if not dow.empty else "N/A"
    trough_day = str(dow.loc[dow["avg_units"].idxmin(), "day_name"]) if not dow.empty else "N/A"

    weekend_avg = float(df.loc[df["dayofweek"] >= 5, "units_sold"].mean()) if (df["dayofweek"] >= 5).any() else overall_mean
    weekday_avg = float(df.loc[df["dayofweek"] < 5, "units_sold"].mean()) if (df["dayofweek"] < 5).any() else overall_mean
    weekend_lift_pct = ((weekend_avg - weekday_avg) / weekday_avg * 100.0) if weekday_avg > 0 else 0.0

    # Month-of-year profile
    df["month_num"] = df["date"].dt.month
    month_prof = (
        df.groupby("month_num", as_index=False)["units_sold"]
        .mean()
        .rename(columns={"units_sold": "avg_units"})
        .sort_values("month_num")
    )
    month_prof["month_name"] = month_prof["month_num"].apply(lambda m: MONTH_NAMES[int(m) - 1])
    month_prof["seasonal_index"] = month_prof["avg_units"] / denom

    peak_month = str(month_prof.loc[month_prof["avg_units"].idxmax(), "month_name"]) if not month_prof.empty else "N/A"
    trough_month = str(month_prof.loc[month_prof["avg_units"].idxmin(), "month_name"]) if not month_prof.empty else "N/A"

    # Additive decomposition: Trend (centered 28-day mean) + Day-of-Week Seasonal + Residual
    decomp = df[["date", "units_sold", "dayofweek"]].copy()
    decomp["trend"] = (
        decomp["units_sold"]
        .rolling(window=28, center=True, min_periods=7)
        .mean()
        .ffill()
        .bfill()
    )
    detrended = decomp["units_sold"] - decomp["trend"]
    dow_effect = detrended.groupby(decomp["dayofweek"]).transform("mean")
    decomp["seasonal"] = dow_effect
    decomp["residual"] = decomp["units_sold"] - decomp["trend"] - decomp["seasonal"]

    resid_var = float(np.var(decomp["residual"]))
    seasonal_plus_resid_var = float(np.var(decomp["seasonal"] + decomp["residual"]))
    if seasonal_plus_resid_var > 0:
        weekly_strength = max(0.0, 1.0 - (resid_var / seasonal_plus_resid_var))
    else:
        weekly_strength = 0.0

    return SeasonalitySummary(
        peak_day=peak_day,
        trough_day=trough_day,
        weekend_lift_pct=float(weekend_lift_pct),
        peak_month=peak_month,
        trough_month=trough_month,
        weekly_seasonal_strength=float(weekly_strength),
        dow_profile=dow,
        month_profile=month_prof,
        decomposition=decomp[["date", "units_sold", "trend", "seasonal", "residual"]],
    )
