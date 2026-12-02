"""Reorder proposal generation and user-confirmed submission workflow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from urllib.parse import urlparse

import pandas as pd
import requests


@dataclass
class OrderingServiceConfig:
    endpoint_url: str
    api_key_configured: bool
    masked_endpoint: str
    is_configured: bool


def _mask_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def get_ordering_service_config() -> OrderingServiceConfig:
    """Read optional external purchasing/ERP API settings from environment variables."""
    url = os.environ.get("RETAIL_ORDER_API_URL", "").strip()
    key = os.environ.get("RETAIL_ORDER_API_KEY", "").strip()
    return OrderingServiceConfig(
        endpoint_url=url,
        api_key_configured=bool(key),
        masked_endpoint=_mask_url(url),
        is_configured=bool(url),
    )


def build_reorder_proposals(
    watchlist_df: pd.DataFrame,
    case_pack_size: int = 1,
    min_order_qty: int = 1,
) -> pd.DataFrame:
    """Create draft purchase-order proposals from the inventory watchlist.

    Only store-product pairs with `suggested_order_qty > 0` are proposed.
    Rounding respects optional case-pack and MOQ constraints.
    """
    if watchlist_df.empty:
        return pd.DataFrame()

    candidates = watchlist_df[
        watchlist_df["suggested_order_qty"].notna() & (watchlist_df["suggested_order_qty"] > 0)
    ].copy()
    if candidates.empty:
        return pd.DataFrame()

    pack = max(1, int(case_pack_size))
    moq = max(1, int(min_order_qty))

    def _round_qty(raw_qty: float) -> int:
        qty = max(moq, int(math.ceil(float(raw_qty) / pack) * pack))
        return qty

    candidates["recommended_order_qty"] = candidates["suggested_order_qty"].apply(_round_qty)
    candidates["approved_order_qty"] = candidates["recommended_order_qty"]
    candidates["approve_order"] = candidates["risk_status"] == "Critical Shortage"

    cols = [
        "approve_order",
        "store_id",
        "store_name",
        "product_id",
        "product_name",
        "risk_status",
        "current_stock",
        "forecast_demand",
        "days_of_cover",
        "recommended_order_qty",
        "approved_order_qty",
    ]
    available_cols = [c for c in cols if c in candidates.columns]
    return candidates[available_cols].reset_index(drop=True)


def submit_confirmed_orders(
    approved_orders_df: pd.DataFrame,
    confirmed_by_user: bool,
    config: OrderingServiceConfig | None = None,
    timeout_seconds: int = 10,
) -> dict[str, object]:
    """Submit user-reviewed and explicitly confirmed reorder items.

    Requires `confirmed_by_user=True`. When no external ordering API is configured,
    records the batch in Simulated Mode instead of claiming a real ERP dispatch.
    """
    if not confirmed_by_user:
        raise ValueError(
            "Explicit user confirmation is required before creating or sending any reorder."
        )

    if approved_orders_df.empty:
        raise ValueError("No reorder lines were selected for submission.")

    selected = approved_orders_df.copy()
    if "approve_order" in selected.columns:
        selected = selected[selected["approve_order"] == True]  # noqa: E712
    selected = selected[selected["approved_order_qty"] > 0].copy()

    if selected.empty:
        raise ValueError("Select at least one item with an approved quantity greater than 0.")

    cfg = config or get_ordering_service_config()
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    order_ref = f"PO-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    line_items = [
        {
            "store_id": str(row.get("store_id", "STORE-DEFAULT")),
            "product_id": str(row["product_id"]),
            "product_name": str(row.get("product_name", row["product_id"])),
            "order_qty": int(row["approved_order_qty"]),
            "risk_status": str(row.get("risk_status", "")),
        }
        for _, row in selected.iterrows()
    ]
    total_units = sum(item["order_qty"] for item in line_items)

    if not cfg.is_configured:
        return {
            "order_reference": f"SIM-{order_ref}",
            "mode": "Simulated Mode (No External Ordering Service Configured)",
            "status": "Recorded Locally (Simulated)",
            "timestamp_utc": timestamp_utc,
            "line_count": len(line_items),
            "total_units": total_units,
            "line_items": line_items,
        }

    api_key = os.environ.get("RETAIL_ORDER_API_KEY", "").strip()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "order_reference": order_ref,
        "timestamp_utc": timestamp_utc,
        "items": line_items,
    }
    resp = requests.post(
        cfg.endpoint_url,
        json=payload,
        headers=headers,
        timeout=timeout_seconds,
    )
    resp.raise_for_status()

    return {
        "order_reference": order_ref,
        "mode": f"Live External Ordering API ({cfg.masked_endpoint})",
        "status": f"Submitted (HTTP {resp.status_code})",
        "timestamp_utc": timestamp_utc,
        "line_count": len(line_items),
        "total_units": total_units,
        "line_items": line_items,
    }
