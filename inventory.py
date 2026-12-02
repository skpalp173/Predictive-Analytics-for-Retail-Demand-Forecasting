"""Step 9 & Step 10: Inventory insights, shortage flagging, and decision support."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.forecaster import MODEL_RANDOM_FOREST, train_and_forecast_product


@dataclass
class InventoryInsight:
    store_id: str
    store_name: str
    product_id: str
    product_name: str
    category: str
    current_stock: float | None
    horizon_days: int
    forecast_total_demand: float
    forecast_avg_daily: float
    safety_stock_units: float
    required_stock_with_buffer: float
    projected_gap: float | None
    days_of_stock_cover: float | None
    risk_status: str
    suggested_order_qty: float | None
    recommendation: str


def evaluate_product_inventory(
    product_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    lead_time_days: int = 7,
    safety_stock_days: int = 5,
) -> InventoryInsight:
    """Compare forecast demand against current stock and flag shortage risks.

    Note: `suggested_order_qty` is a deterministic decision-support calculation
    for planner review, not an automated purchasing or reordering trigger.
    """
    df = product_df.sort_values("date")
    sid = str(df["store_id"].iloc[0]) if "store_id" in df.columns else "STORE-DEFAULT"
    sname = str(df["store_name"].iloc[0]) if "store_name" in df.columns else sid
    pid = str(df["product_id"].iloc[0])
    pname = str(df["product_name"].iloc[0])
    category = str(df["category"].iloc[0])

    valid_stock = df["current_stock"].dropna()
    current_stock = float(valid_stock.iloc[-1]) if not valid_stock.empty else None

    horizon_days = len(forecast_df)
    forecast_total = float(forecast_df["predicted_units"].sum())
    forecast_avg_daily = forecast_total / max(1, horizon_days)

    safety_stock_units = forecast_avg_daily * max(0, safety_stock_days)
    lead_time_demand = forecast_avg_daily * max(0, lead_time_days)
    required_stock = forecast_total + safety_stock_units

    if current_stock is None:
        return InventoryInsight(
            store_id=sid,
            store_name=sname,
            product_id=pid,
            product_name=pname,
            category=category,
            current_stock=None,
            horizon_days=horizon_days,
            forecast_total_demand=round(forecast_total, 1),
            forecast_avg_daily=round(forecast_avg_daily, 2),
            safety_stock_units=round(safety_stock_units, 1),
            required_stock_with_buffer=round(required_stock, 1),
            projected_gap=None,
            days_of_stock_cover=None,
            risk_status="Unknown Stock",
            suggested_order_qty=None,
            recommendation=(
                "No current stock column or stock count found in CSV. Add `current_stock` "
                "values to enable shortage alerts."
            ),
        )

    days_cover = (
        current_stock / forecast_avg_daily
        if forecast_avg_daily > 0
        else float("inf")
    )
    projected_gap = current_stock - forecast_total
    suggested_order = max(0.0, required_stock - current_stock)

    if current_stock < lead_time_demand or current_stock < forecast_total * 0.75:
        risk_status = "Critical Shortage"
        recommendation = (
            f"Current stock ({current_stock:.0f} units) covers ~{days_cover:.1f} days, below "
            f"the {horizon_days}-day forecast ({forecast_total:.0f} units). Prioritize "
            f"reviewing a replenishment order of ~{suggested_order:.0f} units."
        )
    elif current_stock < required_stock:
        risk_status = "Low Stock Warning"
        recommendation = (
            f"Stock ({current_stock:.0f} units) covers raw {horizon_days}-day demand "
            f"({forecast_total:.0f} units) or falls short of the {safety_stock_days}-day "
            f"safety buffer ({required_stock:.0f} units needed). Consider planning "
            f"~{suggested_order:.0f} units."
        )
    elif days_cover > max(horizon_days * 2.5, 90):
        risk_status = "Overstock"
        recommendation = (
            f"Stock ({current_stock:.0f} units) covers ~{days_cover:.0f} days of demand. "
            "Hold new reorders and consider promotional clearance."
        )
    else:
        risk_status = "Healthy"
        recommendation = (
            f"Stock ({current_stock:.0f} units) comfortably covers the {horizon_days}-day "
            f"forecast plus buffer (~{days_cover:.1f} days of cover)."
        )

    return InventoryInsight(
        store_id=sid,
        store_name=sname,
        product_id=pid,
        product_name=pname,
        category=category,
        current_stock=round(current_stock, 0),
        horizon_days=horizon_days,
        forecast_total_demand=round(forecast_total, 1),
        forecast_avg_daily=round(forecast_avg_daily, 2),
        safety_stock_units=round(safety_stock_units, 1),
        required_stock_with_buffer=round(required_stock, 1),
        projected_gap=round(projected_gap, 1),
        days_of_stock_cover=round(days_cover, 1) if np.isfinite(days_cover) else None,
        risk_status=risk_status,
        suggested_order_qty=round(suggested_order, 0),
        recommendation=recommendation,
    )


def evaluate_all_products_inventory(
    cleaned_df: pd.DataFrame,
    horizon_days: int = 30,
    model_name: str = MODEL_RANDOM_FOREST,
    lead_time_days: int = 7,
    safety_stock_days: int = 5,
    future_external_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run store-product forecasts across all SKUs and return a unified risk table."""
    group_cols = ["store_id", "product_id"] if "store_id" in cleaned_df.columns else ["product_id"]
    rows: list[dict[str, object]] = []
    for _, grp in cleaned_df.groupby(group_cols, sort=True):
        try:
            res = train_and_forecast_product(
                grp,
                horizon_days=horizon_days,
                model_name=model_name,
                future_external_df=future_external_df,
            )
            insight = evaluate_product_inventory(
                grp,
                res.forecast_df,
                lead_time_days=lead_time_days,
                safety_stock_days=safety_stock_days,
            )
            rows.append(
                {
                    "store_id": insight.store_id,
                    "store_name": insight.store_name,
                    "product_id": insight.product_id,
                    "product_name": insight.product_name,
                    "category": insight.category,
                    "current_stock": insight.current_stock,
                    "forecast_demand": insight.forecast_total_demand,
                    "avg_daily_forecast": insight.forecast_avg_daily,
                    "required_with_buffer": insight.required_stock_with_buffer,
                    "projected_gap": insight.projected_gap,
                    "days_of_cover": insight.days_of_stock_cover,
                    "risk_status": insight.risk_status,
                    "suggested_order_qty": insight.suggested_order_qty,
                    "test_mae": res.metrics.mae,
                    "test_smape_pct": res.metrics.smape_pct,
                }
            )
        except ValueError:
            continue

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        severity_rank = {
            "Critical Shortage": 0,
            "Low Stock Warning": 1,
            "Unknown Stock": 2,
            "Healthy": 3,
            "Overstock": 4,
        }
        summary_df["_rank"] = summary_df["risk_status"].map(severity_rank).fillna(5)
        summary_df = summary_df.sort_values(["_rank", "projected_gap"]).drop(columns=["_rank"]).reset_index(drop=True)
    return summary_df
