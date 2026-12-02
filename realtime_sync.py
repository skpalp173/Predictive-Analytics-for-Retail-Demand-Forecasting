"""Configurable real-time sales integration layer with honest demo mode."""

from __future__ import annotations

from dataclasses import dataclass
import os
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from src.data_loader import clean_sales_data, CleaningReport


@dataclass
class RealtimeConfig:
    endpoint_url: str
    api_key_configured: bool
    masked_endpoint: str
    is_configured: bool


def _mask_endpoint(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def get_realtime_config() -> RealtimeConfig:
    """Read live POS/ERP endpoint configuration from environment variables.

    Never exposes or logs API keys.
    """
    url = os.environ.get("RETAIL_POS_API_URL", "").strip()
    key = os.environ.get("RETAIL_POS_API_KEY", "").strip()
    return RealtimeConfig(
        endpoint_url=url,
        api_key_configured=bool(key),
        masked_endpoint=_mask_endpoint(url),
        is_configured=bool(url),
    )


def fetch_live_sales_updates(
    config: RealtimeConfig | None = None,
    timeout_seconds: int = 8,
) -> pd.DataFrame:
    """Fetch incremental sales records from a configured HTTP JSON POS endpoint."""
    cfg = config or get_realtime_config()
    if not cfg.is_configured:
        raise RuntimeError(
            "Real-time POS integration is not configured. Set RETAIL_POS_API_URL "
            "(and optional RETAIL_POS_API_KEY) environment variables, or use Demo Mode."
        )

    api_key = os.environ.get("RETAIL_POS_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = requests.get(cfg.endpoint_url, headers=headers, timeout=timeout_seconds)
    resp.raise_for_status()
    payload = resp.json()

    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise ValueError("Live POS endpoint returned an empty or invalid JSON payload (expected a list of records).")
    return pd.DataFrame(records)


def generate_demo_pos_batch(
    cleaned_df: pd.DataFrame,
    num_days: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a clearly labeled DEMO / SIMULATED incremental sales & stock update.

    Advances the dataset by `num_days` beyond the latest date in `cleaned_df`
    using recent store-product averages with synthetic noise.
    """
    rng = np.random.default_rng(seed)
    last_date = pd.to_datetime(cleaned_df["date"]).max()
    rows: list[dict[str, object]] = []

    for (sid, pid), grp in cleaned_df.groupby(["store_id", "product_id"], sort=True):
        grp = grp.sort_values("date")
        recent_avg = float(grp.tail(14)["units_sold"].mean())
        recent_std = max(1.0, float(grp.tail(14)["units_sold"].std()) if len(grp) > 1 else recent_avg * 0.15)
        valid_stock = grp["current_stock"].dropna()
        stock_level = float(valid_stock.iloc[-1]) if not valid_stock.empty else np.nan
        valid_price = grp["unit_price"].dropna()
        unit_price = float(valid_price.iloc[-1]) if not valid_price.empty else np.nan
        store_name = str(grp["store_name"].iloc[0])
        product_name = str(grp["product_name"].iloc[0])
        category = str(grp["category"].iloc[0])

        for d in range(1, num_days + 1):
            dt = last_date + pd.Timedelta(days=d)
            weekend_mult = 1.2 if dt.day_of_week >= 5 else 1.0
            simulated_units = max(0, int(round(rng.normal(recent_avg * weekend_mult, recent_std * 0.6))))
            if not np.isnan(stock_level):
                stock_level = max(0.0, stock_level - simulated_units)

            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "store_id": sid,
                    "store_name": store_name,
                    "product_id": pid,
                    "product_name": product_name,
                    "category": category,
                    "units_sold": simulated_units,
                    "unit_price": unit_price,
                    "current_stock": stock_level,
                    "is_promo": 0,
                    "data_source": "DEMO_REALTIME_SIMULATED",
                }
            )

    return pd.DataFrame(rows)


def apply_sales_updates(
    existing_cleaned_df: pd.DataFrame,
    incoming_raw_df: pd.DataFrame,
    preserve_sample_flag: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Merge incoming live or demo sales updates with existing data and re-clean."""
    base_cols = [
        "date",
        "store_id",
        "store_name",
        "product_id",
        "product_name",
        "category",
        "units_sold",
        "unit_price",
        "current_stock",
        "is_promo",
    ]
    base = existing_cleaned_df[base_cols].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.strftime("%Y-%m-%d")

    combined = pd.concat([base, incoming_raw_df], ignore_index=True)
    return clean_sales_data(combined, is_sample_data=preserve_sample_flag)
