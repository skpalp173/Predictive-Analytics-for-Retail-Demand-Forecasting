"""Step 1 & Step 2: Load, validate, clean, and preprocess multi-store retail sales CSV data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("date", "product_id", "units_sold")

SCHEMA_GUIDE = [
    {
        "Column": "date",
        "Required": "Yes",
        "Plain-Language Description": "Calendar date of the sales record (e.g., 2026-03-15).",
        "Accepted Aliases": "date, order_date, sales_date",
    },
    {
        "Column": "product_id",
        "Required": "Yes",
        "Plain-Language Description": "Unique SKU or identifier for each product.",
        "Accepted Aliases": "product_id, sku, item_id",
    },
    {
        "Column": "units_sold",
        "Required": "Yes",
        "Plain-Language Description": "Non-negative number of units sold on that date.",
        "Accepted Aliases": "units_sold, quantity, qty, sales, demand",
    },
    {
        "Column": "store_id",
        "Required": "No (Multi-Store)",
        "Plain-Language Description": (
            "Store or branch identifier (e.g., STR-01). Validated when present; "
            "omitted single-store CSVs default to STORE-DEFAULT."
        ),
        "Accepted Aliases": "store_id, store, store_code, location_id, branch_id, shop_id",
    },
    {
        "Column": "store_name",
        "Required": "No",
        "Plain-Language Description": "Human-readable store name (defaults to store_id if omitted).",
        "Accepted Aliases": "store_name, location_name, branch_name, shop_name",
    },
    {
        "Column": "product_name",
        "Required": "No",
        "Plain-Language Description": "Display name for the product (defaults to product_id if omitted).",
        "Accepted Aliases": "product_name, item_name, name",
    },
    {
        "Column": "category",
        "Required": "No",
        "Plain-Language Description": "Product category label (defaults to 'General' if omitted).",
        "Accepted Aliases": "category",
    },
    {
        "Column": "current_stock",
        "Required": "No",
        "Plain-Language Description": "Latest inventory count on hand per product/store; needed for shortage alerts.",
        "Accepted Aliases": "current_stock, stock, inventory, stock_on_hand",
    },
    {
        "Column": "unit_price",
        "Required": "No",
        "Plain-Language Description": "Selling price per unit (used for revenue summaries, model features, and pricing insights).",
        "Accepted Aliases": "unit_price, price",
    },
    {
        "Column": "is_promo",
        "Required": "No",
        "Plain-Language Description": "Promotional indicator (1 = promo active, 0 = regular price).",
        "Accepted Aliases": "is_promo, promo",
    },
]

COLUMN_ALIASES = {
    "order_date": "date",
    "sales_date": "date",
    "sku": "product_id",
    "item_id": "product_id",
    "item_name": "product_name",
    "name": "product_name",
    "quantity": "units_sold",
    "qty": "units_sold",
    "sales": "units_sold",
    "demand": "units_sold",
    "price": "unit_price",
    "stock": "current_stock",
    "inventory": "current_stock",
    "stock_on_hand": "current_stock",
    "promo": "is_promo",
    "store": "store_id",
    "store_code": "store_id",
    "location_id": "store_id",
    "branch_id": "store_id",
    "shop_id": "store_id",
    "location_name": "store_name",
    "branch_name": "store_name",
    "shop_name": "store_name",
}


@dataclass
class CleaningReport:
    """Audit trail of data cleaning and preprocessing operations."""

    raw_rows: int
    cleaned_rows: int
    invalid_date_rows: int
    missing_product_id_rows: int
    missing_store_id_rows: int
    negative_units_rows: int
    missing_units_imputed: int
    duplicate_rows_merged: int
    calendar_gaps_filled: int
    missing_stock_filled: int
    num_products: int
    num_stores: int
    is_multi_store: bool
    date_min: str
    date_max: str
    is_sample_data: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    normalized = []
    for col in df.columns:
        clean_col = str(col).strip().lower().replace(" ", "_")
        normalized.append(COLUMN_ALIASES.get(clean_col, clean_col))
    df.columns = normalized
    return df


def load_raw_csv(source: Union[str, Path, BinaryIO]) -> pd.DataFrame:
    """Read a CSV file path or file-like object and normalize column names."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "The CSV file is empty. Please provide a CSV with column headers "
            "(`date`, `product_id`, `units_sold`) and at least one row of sales data."
        ) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Could not read the file as UTF-8 text. Please export or save your spreadsheet as a standard UTF-8 CSV file."
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"The file could not be parsed as a valid comma-separated CSV ({exc})."
        ) from exc
    return _normalize_columns(df)


def clean_sales_data(
    raw_df: pd.DataFrame,
    is_sample_data: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate, clean, deduplicate, and standardize daily multi-store retail sales data.

    Cleaning steps:
    1. Validate required columns (`date`, `product_id`, `units_sold`).
    2. Parse `date` and drop unparseable date rows.
    3. Drop rows with missing/blank `product_id`, and validate `store_id` if present
       (defaulting to `STORE-DEFAULT` for single-store CSVs).
    4. Coerce `units_sold` to numeric, remove invalid negative values, and
       impute isolated missing `units_sold` with the store-product median.
    5. Coerce optional numeric columns (`unit_price`, `current_stock`, `is_promo`).
    6. Merge duplicate `(store_id, product_id, date)` rows by summing `units_sold`.
    7. Reindex each `(store_id, product_id)` pair onto a continuous daily calendar
       (filling missing days with 0 units sold and forward/back-filling price and stock).
    """
    df = _normalize_columns(raw_df)
    raw_rows = len(df)

    if df.empty:
        raise ValueError(
            "The CSV contains column headers but no data rows. Please include at least one sales record."
        )

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        alias_hints = {
            "date": "date (or order_date / sales_date)",
            "product_id": "product_id (or sku / item_id)",
            "units_sold": "units_sold (or quantity / qty / sales / demand)",
        }
        missing_text = ", ".join(alias_hints[c] for c in missing_required)
        raise ValueError(
            f"Your CSV is missing required column(s): {missing_text}. "
            "Every row needs a date, a product identifier, and non-negative units sold."
        )

    detected_sample = is_sample_data
    if "data_source" in df.columns:
        sample_flag = df["data_source"].astype(str).str.upper().eq("SAMPLE_ILLUSTRATIVE").any()
        detected_sample = bool(detected_sample or sample_flag)

    # 1. Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_date_mask = df["date"].isna()
    invalid_date_rows = int(invalid_date_mask.sum())
    df = df.loc[~invalid_date_mask].copy()

    # 2. Validate product_id
    df["product_id"] = df["product_id"].astype("string").str.strip()
    missing_pid_mask = (
        df["product_id"].isna()
        | (df["product_id"] == "")
        | (df["product_id"].str.lower().isin(["nan", "none", "null"]))
    )
    missing_product_id_rows = int(missing_pid_mask.sum())
    df = df.loc[~missing_pid_mask].copy()

    # 2b. Validate store_id when provided; default to STORE-DEFAULT if absent
    if "store_id" in df.columns:
        df["store_id"] = df["store_id"].astype("string").str.strip()
        missing_sid_mask = (
            df["store_id"].isna()
            | (df["store_id"] == "")
            | (df["store_id"].str.lower().isin(["nan", "none", "null"]))
        )
        missing_store_id_rows = int(missing_sid_mask.sum())
        df = df.loc[~missing_sid_mask].copy()
    else:
        df["store_id"] = "STORE-DEFAULT"
        missing_store_id_rows = 0

    if df.empty:
        raise ValueError(
            "No valid rows remain after removing rows with unparseable dates, blank product IDs, "
            "or blank store IDs. Check that `date` uses YYYY-MM-DD and identifiers are non-empty."
        )

    # 3. Clean units_sold
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    negative_mask = df["units_sold"] < 0
    negative_units_rows = int(negative_mask.sum())
    df = df.loc[~negative_mask].copy()

    if df.empty:
        raise ValueError(
            "No valid sales rows remain after removing negative `units_sold` entries. "
            "Ensure `units_sold` contains 0 or positive numeric values."
        )

    missing_units_mask = df["units_sold"].isna()
    missing_units_imputed = int(missing_units_mask.sum())
    if missing_units_imputed > 0:
        sp_medians = df.groupby(["store_id", "product_id"])["units_sold"].transform("median")
        prod_medians = df.groupby("product_id")["units_sold"].transform("median")
        global_median = float(df["units_sold"].median()) if df["units_sold"].notna().any() else 0.0
        df["units_sold"] = (
            df["units_sold"].fillna(sp_medians).fillna(prod_medians).fillna(global_median)
        )
    df["units_sold"] = df["units_sold"].clip(lower=0.0)

    # 4. Optional metadata columns
    if "store_name" not in df.columns:
        df["store_name"] = np.where(
            df["store_id"] == "STORE-DEFAULT", "Default Store", df["store_id"].astype(str)
        )
    else:
        df["store_name"] = df["store_name"].fillna(df["store_id"]).astype(str).str.strip()

    if "product_name" not in df.columns:
        df["product_name"] = df["product_id"].astype(str)
    else:
        df["product_name"] = df["product_name"].fillna(df["product_id"]).astype(str).str.strip()

    if "category" not in df.columns:
        df["category"] = "General"
    else:
        df["category"] = df["category"].fillna("General").astype(str).str.strip()

    if "unit_price" not in df.columns:
        df["unit_price"] = np.nan
    else:
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
        df.loc[df["unit_price"] < 0, "unit_price"] = np.nan

    if "current_stock" not in df.columns:
        df["current_stock"] = np.nan
    else:
        df["current_stock"] = pd.to_numeric(df["current_stock"], errors="coerce")
        df.loc[df["current_stock"] < 0, "current_stock"] = np.nan

    if "is_promo" not in df.columns:
        df["is_promo"] = 0
    else:
        df["is_promo"] = (
            pd.to_numeric(df["is_promo"], errors="coerce").fillna(0).clip(0, 1).astype(int)
        )

    # 5. Merge duplicate (store_id, product_id, date) records
    pre_dedup_rows = len(df)
    df = df.sort_values(["store_id", "product_id", "date"])
    df = (
        df.groupby(["store_id", "product_id", "date"], as_index=False)
        .agg(
            {
                "store_name": "first",
                "product_name": "first",
                "category": "first",
                "units_sold": "sum",
                "unit_price": "mean",
                "current_stock": "last",
                "is_promo": "max",
            }
        )
    )
    duplicate_rows_merged = pre_dedup_rows - len(df)

    # 6. Continuous daily calendar per (store_id, product_id)
    filled_frames: list[pd.DataFrame] = []
    calendar_gaps_filled = 0
    missing_stock_before_fill = int(df["current_stock"].isna().sum())

    for (sid, pid), grp in df.groupby(["store_id", "product_id"], sort=True):
        grp = grp.sort_values("date").set_index("date")
        full_idx = pd.date_range(grp.index.min(), grp.index.max(), freq="D")
        calendar_gaps_filled += max(0, len(full_idx) - len(grp))

        reindexed = grp.reindex(full_idx)
        reindexed.index.name = "date"
        reindexed["store_id"] = str(sid)
        reindexed["product_id"] = str(pid)
        reindexed["store_name"] = reindexed["store_name"].ffill().bfill()
        reindexed["product_name"] = reindexed["product_name"].ffill().bfill()
        reindexed["category"] = reindexed["category"].ffill().bfill()
        reindexed["units_sold"] = reindexed["units_sold"].fillna(0.0)
        reindexed["is_promo"] = reindexed["is_promo"].fillna(0).astype(int)
        reindexed["unit_price"] = reindexed["unit_price"].ffill().bfill()
        reindexed["current_stock"] = reindexed["current_stock"].ffill().bfill()
        filled_frames.append(reindexed.reset_index())

    cleaned_df = pd.concat(filled_frames, ignore_index=True)
    cleaned_df["store_id"] = cleaned_df["store_id"].astype(str)
    cleaned_df["product_id"] = cleaned_df["product_id"].astype(str)
    cleaned_df["units_sold"] = cleaned_df["units_sold"].astype(float)
    cleaned_df["revenue"] = (
        cleaned_df["units_sold"] * cleaned_df["unit_price"].fillna(0.0)
    )

    missing_stock_filled = max(
        0,
        missing_stock_before_fill - int(cleaned_df["current_stock"].isna().sum()),
    )

    cleaned_df = cleaned_df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    num_stores = int(cleaned_df["store_id"].nunique())

    report = CleaningReport(
        raw_rows=raw_rows,
        cleaned_rows=len(cleaned_df),
        invalid_date_rows=invalid_date_rows,
        missing_product_id_rows=missing_product_id_rows,
        missing_store_id_rows=missing_store_id_rows,
        negative_units_rows=negative_units_rows,
        missing_units_imputed=missing_units_imputed,
        duplicate_rows_merged=duplicate_rows_merged,
        calendar_gaps_filled=calendar_gaps_filled,
        missing_stock_filled=missing_stock_filled,
        num_products=int(cleaned_df["product_id"].nunique()),
        num_stores=num_stores,
        is_multi_store=num_stores > 1,
        date_min=cleaned_df["date"].min().strftime("%Y-%m-%d"),
        date_max=cleaned_df["date"].max().strftime("%Y-%m-%d"),
        is_sample_data=detected_sample,
    )
    return cleaned_df, report


def aggregate_all_stores(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multi-store daily records into total network demand & stock per product."""
    if cleaned_df["store_id"].nunique() <= 1:
        return cleaned_df.copy()

    agg_df = (
        cleaned_df.groupby(["product_id", "date"], as_index=False)
        .agg(
            {
                "product_name": "first",
                "category": "first",
                "units_sold": "sum",
                "unit_price": "mean",
                "current_stock": "sum",
                "is_promo": "max",
                "revenue": "sum",
            }
        )
    )
    # Preserve NaN current_stock if all stores had missing stock on that date
    stock_all_na = (
        cleaned_df.groupby(["product_id", "date"], as_index=False)["current_stock"]
        .apply(lambda s: s.isna().all())
        .rename(columns={"current_stock": "_all_na"})
    )
    agg_df = agg_df.merge(stock_all_na, on=["product_id", "date"], how="left")
    agg_df.loc[agg_df["_all_na"], "current_stock"] = np.nan
    agg_df = agg_df.drop(columns=["_all_na"])

    agg_df["store_id"] = "ALL_STORES"
    agg_df["store_name"] = "All Stores (Aggregated)"
    return agg_df.sort_values(["product_id", "date"]).reset_index(drop=True)
