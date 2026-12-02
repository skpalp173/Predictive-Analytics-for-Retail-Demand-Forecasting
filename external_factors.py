"""Optional, configurable external-factor integration (weather, holidays, macro)."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from typing import BinaryIO, Union
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests


SUPPORTED_EXTERNAL_FACTORS = {
    "temp_c": {
        "group": "Weather",
        "description": "Daily average temperature (°C) by date (and optional store_id).",
    },
    "precipitation_mm": {
        "group": "Weather",
        "description": "Daily precipitation (mm) by date (and optional store_id).",
    },
    "is_holiday": {
        "group": "Holidays",
        "description": "Binary public/retail holiday flag (1 = holiday, 0 = regular day).",
    },
    "macro_index": {
        "group": "Macroeconomic",
        "description": "Macroeconomic consumer/retail demand index (e.g., CPI or confidence index).",
    },
}

EXTERNAL_COLUMN_ALIASES = {
    "temperature": "temp_c",
    "avg_temp": "temp_c",
    "avg_temp_c": "temp_c",
    "rain_mm": "precipitation_mm",
    "precip_mm": "precipitation_mm",
    "holiday": "is_holiday",
    "holiday_flag": "is_holiday",
    "cpi_index": "macro_index",
    "consumer_confidence": "macro_index",
    "store": "store_id",
    "store_code": "store_id",
}

EXTERNAL_INTEGRATION_SPECS = [
    {
        "Factor": "Weather",
        "Env Vars Required": "RETAIL_WEATHER_API_URL (+ optional RETAIL_WEATHER_API_KEY)",
        "CSV Columns": "date, optional store_id, temp_c, precipitation_mm",
    },
    {
        "Factor": "Holidays / Events",
        "Env Vars Required": "RETAIL_HOLIDAYS_API_URL (+ optional RETAIL_HOLIDAYS_API_KEY)",
        "CSV Columns": "date, optional store_id, is_holiday (0/1)",
    },
    {
        "Factor": "Macroeconomic Index",
        "Env Vars Required": "RETAIL_MACRO_API_URL (+ optional RETAIL_MACRO_API_KEY)",
        "CSV Columns": "date, macro_index",
    },
]


@dataclass
class ExternalFactorStatus:
    factor_group: str
    status: str  # "Disabled", "Configured (Endpoint)", "Active (Uploaded CSV)"
    details: str
    env_configured: bool


def _mask_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def get_external_factor_statuses(
    active_columns: list[str] | None = None,
) -> list[ExternalFactorStatus]:
    """Report configuration status for Weather, Holidays, and Macro integrations.

    Integrations remain disabled when credentials/endpoints and external CSV
    columns are absent. No secrets are ever returned.
    """
    active_cols = set(active_columns or [])
    specs = [
        ("Weather", "RETAIL_WEATHER_API_URL", "RETAIL_WEATHER_API_KEY", {"temp_c", "precipitation_mm"}),
        ("Holidays", "RETAIL_HOLIDAYS_API_URL", "RETAIL_HOLIDAYS_API_KEY", {"is_holiday"}),
        ("Macroeconomic", "RETAIL_MACRO_API_URL", "RETAIL_MACRO_API_KEY", {"macro_index"}),
    ]
    statuses: list[ExternalFactorStatus] = []
    for label, url_env, key_env, cols in specs:
        url_val = os.environ.get(url_env, "").strip()
        key_present = bool(os.environ.get(key_env, "").strip())
        matched_cols = sorted(cols & active_cols)

        if matched_cols:
            statuses.append(
                ExternalFactorStatus(
                    factor_group=label,
                    status="Active (Uploaded Data)",
                    details=f"Using columns: {', '.join(matched_cols)}.",
                    env_configured=bool(url_val),
                )
            )
        elif url_val:
            auth_note = "API key detected" if key_present else "no API key set"
            statuses.append(
                ExternalFactorStatus(
                    factor_group=label,
                    status="Configured (Endpoint)",
                    details=f"Endpoint {_mask_url(url_val)} ({auth_note}).",
                    env_configured=True,
                )
            )
        else:
            statuses.append(
                ExternalFactorStatus(
                    factor_group=label,
                    status="Disabled",
                    details=f"Missing data source. Set {url_env} (and {key_env}) or upload an external-factors CSV.",
                    env_configured=False,
                )
            )
    return statuses


def parse_external_factors_csv(source: Union[str, Path, BinaryIO, bytes]) -> pd.DataFrame:
    """Parse and validate an optional external-factors CSV."""
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)

    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise ValueError(f"Could not read external-factors CSV: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded external-factors CSV contains no rows.")

    df.columns = [
        EXTERNAL_COLUMN_ALIASES.get(str(c).strip().lower().replace(" ", "_"), str(c).strip().lower().replace(" ", "_"))
        for c in df.columns
    ]
    if "date" not in df.columns:
        raise ValueError("External-factors CSV must include a `date` column (e.g., YYYY-MM-DD).")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    if df.empty:
        raise ValueError("External-factors CSV has no valid parseable dates in `date`.")

    available_factors = [c for c in SUPPORTED_EXTERNAL_FACTORS if c in df.columns]
    if not available_factors:
        supported = ", ".join(SUPPORTED_EXTERNAL_FACTORS.keys())
        raise ValueError(
            f"External-factors CSV must include at least one supported factor column: {supported}."
        )

    keep_cols = ["date"] + (["store_id"] if "store_id" in df.columns else []) + available_factors
    df = df[keep_cols].copy()
    if "store_id" in df.columns:
        df["store_id"] = df["store_id"].astype(str).str.strip()

    for col in available_factors:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col == "is_holiday":
            df[col] = df[col].fillna(0).clip(0, 1).astype(float)

    group_cols = ["date", "store_id"] if "store_id" in df.columns else ["date"]
    df = df.groupby(group_cols, as_index=False).mean(numeric_only=True)
    return df.sort_values(group_cols).reset_index(drop=True)


def fetch_configured_external_factors(timeout_seconds: int = 8) -> tuple[pd.DataFrame | None, list[str]]:
    """Fetch JSON records from any configured external-factor endpoints.

    Returns (merged_df_or_None, messages). Never exposes secret tokens.
    """
    endpoints = [
        ("Weather", "RETAIL_WEATHER_API_URL", "RETAIL_WEATHER_API_KEY"),
        ("Holidays", "RETAIL_HOLIDAYS_API_URL", "RETAIL_HOLIDAYS_API_KEY"),
        ("Macroeconomic", "RETAIL_MACRO_API_URL", "RETAIL_MACRO_API_KEY"),
    ]
    frames: list[pd.DataFrame] = []
    messages: list[str] = []

    for label, url_env, key_env in endpoints:
        url = os.environ.get(url_env, "").strip()
        if not url:
            continue
        api_key = os.environ.get(key_env, "").strip()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
            records = payload.get("records", payload) if isinstance(payload, dict) else payload
            if not isinstance(records, list) or not records:
                messages.append(f"{label} endpoint returned no records.")
                continue
            raw_ext = pd.DataFrame(records)
            csv_buf = BytesIO(raw_ext.to_csv(index=False).encode("utf-8"))
            parsed = parse_external_factors_csv(csv_buf)
            frames.append(parsed)
            messages.append(f"{label}: loaded {len(parsed)} factor rows from configured endpoint.")
        except Exception as exc:
            messages.append(f"{label} endpoint failed ({type(exc).__name__}): {exc}")

    if not frames:
        return None, messages

    merged = frames[0]
    for nxt in frames[1:]:
        join_cols = ["date", "store_id"] if ("store_id" in merged.columns and "store_id" in nxt.columns) else ["date"]
        merged = merged.merge(nxt, on=join_cols, how="outer")
    return merged, messages


def merge_external_factors(
    sales_df: pd.DataFrame,
    external_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Left-join optional external factors onto cleaned sales data."""
    df = sales_df.copy()
    if external_df is None or external_df.empty:
        return df, []

    factor_cols = [c for c in SUPPORTED_EXTERNAL_FACTORS if c in external_df.columns]
    if not factor_cols:
        return df, []

    if "store_id" in external_df.columns and "store_id" in df.columns:
        merged = df.merge(
            external_df[["date", "store_id"] + factor_cols],
            on=["date", "store_id"],
            how="left",
        )
    else:
        ext_daily = external_df.groupby("date", as_index=False)[factor_cols].mean(numeric_only=True)
        merged = df.merge(ext_daily, on="date", how="left")

    # Fill missing external values smoothly using forward/back fill per store or overall median
    active_cols: list[str] = []
    for col in factor_cols:
        if merged[col].notna().any():
            if col == "is_holiday":
                merged[col] = merged[col].fillna(0.0)
            else:
                merged[col] = merged[col].ffill().bfill().fillna(float(merged[col].median()))
            active_cols.append(col)
        else:
            merged = merged.drop(columns=[col])

    return merged, active_cols
