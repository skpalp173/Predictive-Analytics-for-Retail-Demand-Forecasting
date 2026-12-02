"""Model-generated stock planning recommendations with transparent reasoning."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.analytics import SeasonalitySummary, TrendSummary
from src.forecaster import ForecastResult
from src.inventory import InventoryInsight


@dataclass
class PlanningRecommendation:
    rec_id: str
    priority: str  # "High", "Medium", "Low"
    category: str
    suggestion: str
    reason: str
    source_label: str = "Model-Generated Suggestion (Requires User Decision)"


def generate_planning_recommendations(
    product_df: pd.DataFrame,
    trend_summary: TrendSummary,
    seasonality: SeasonalitySummary,
    forecast_result: ForecastResult,
    inventory_insight: InventoryInsight,
) -> list[PlanningRecommendation]:
    """Synthesize forecasts, sales history, and stock levels into explainable suggestions.

    All outputs are transparent model-generated planning suggestions derived from
    observed data, holdout metrics, and inventory thresholds—clearly separated
    from user decisions.
    """
    recs: list[PlanningRecommendation] = []
    pid = inventory_insight.product_id
    sid = inventory_insight.store_id
    prefix = f"{sid}:{pid}"

    # 1. Replenishment / Stock Risk Recommendation
    if inventory_insight.risk_status == "Critical Shortage":
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:shortage",
                priority="High",
                category="Replenishment Urgency",
                suggestion=(
                    f"Consider expediting a replenishment order of ~{inventory_insight.suggested_order_qty:,.0f} units "
                    f"for {inventory_insight.product_name} ({sid})."
                ),
                reason=(
                    f"Current stock ({inventory_insight.current_stock:,.0f} units, ~{inventory_insight.days_of_stock_cover:.1f} days cover) "
                    f"is below projected {inventory_insight.horizon_days}-day demand ({inventory_insight.forecast_total_demand:,.0f} units) "
                    f"plus the {inventory_insight.safety_stock_units:,.0f}-unit safety buffer."
                ),
            )
        )
    elif inventory_insight.risk_status == "Low Stock Warning":
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:buffer",
                priority="Medium",
                category="Safety Buffer",
                suggestion=(
                    f"Schedule a standard replenishment of ~{inventory_insight.suggested_order_qty:,.0f} units "
                    f"to restore full buffer coverage."
                ),
                reason=(
                    f"Stock ({inventory_insight.current_stock:,.0f} units) covers baseline demand or approaches the "
                    f"safety threshold ({inventory_insight.required_stock_with_buffer:,.0f} units required with buffer)."
                ),
            )
        )
    elif inventory_insight.risk_status == "Overstock":
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:overstock",
                priority="Medium",
                category="Overstock Control",
                suggestion="Pause new purchase orders and evaluate targeted promotional sell-through.",
                reason=(
                    f"On-hand inventory ({inventory_insight.current_stock:,.0f} units) represents "
                    f"~{inventory_insight.days_of_stock_cover:.0f} days of forecast demand, tying up working capital."
                ),
            )
        )
    elif inventory_insight.risk_status == "Unknown Stock":
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:missing_stock",
                priority="Medium",
                category="Inventory Data Gap",
                suggestion="Provide current `current_stock` counts to unlock automated shortage sizing.",
                reason="No non-null stock balance was found for this store-product in the uploaded CSV.",
            )
        )
    else:
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:healthy",
                priority="Low",
                category="Stock Status",
                suggestion="Maintain current replenishment cadence; no urgent reorder needed.",
                reason=(
                    f"Stock ({inventory_insight.current_stock:,.0f} units) covers ~{inventory_insight.days_of_stock_cover:.1f} days "
                    f"against the {inventory_insight.horizon_days}-day forecast ({inventory_insight.forecast_total_demand:,.0f} units)."
                ),
            )
        )

    # 2. Forecast Uncertainty / Volatility Buffer Recommendation
    recent_sales = product_df.tail(30)["units_sold"].to_numpy(dtype=float)
    mean_recent = float(np.mean(recent_sales)) if len(recent_sales) else 0.0
    std_recent = float(np.std(recent_sales)) if len(recent_sales) > 1 else 0.0
    cv = (std_recent / mean_recent) if mean_recent > 0 else 0.0

    upper_total = float(forecast_result.forecast_df["upper_bound"].sum())
    spread_pct = (
        ((upper_total - inventory_insight.forecast_total_demand) / inventory_insight.forecast_total_demand * 100.0)
        if inventory_insight.forecast_total_demand > 0
        else 0.0
    )

    if cv >= 0.30 or forecast_result.metrics.smape_pct >= 22.0:
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:volatility",
                priority="Medium",
                category="Uncertainty Buffer",
                suggestion="Consider holding an extra 2–3 days of safety stock for demand spikes.",
                reason=(
                    f"Recent 30-day demand coefficient of variation is {cv:.2f} and holdout sMAPE is "
                    f"{forecast_result.metrics.smape_pct:.1f}% (upper 80% forecast bound is +{spread_pct:.1f}% above point forecast)."
                ),
            )
        )

    # 3. Seasonality & Trend Timing Recommendation
    if abs(seasonality.weekend_lift_pct) >= 15.0:
        direction = "higher" if seasonality.weekend_lift_pct > 0 else "lower"
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:seasonality",
                priority="Low",
                category="Receiving Timing",
                suggestion=f"Align deliveries ahead of {seasonality.peak_day} to prepare for peak weekly traffic.",
                reason=(
                    f"Historical sales show {seasonality.weekend_lift_pct:+.1f}% weekend lift ({direction} weekend demand), "
                    f"with {seasonality.peak_day} averaging highest daily volume and {seasonality.peak_month} as peak month."
                ),
            )
        )

    if abs(trend_summary.growth_pct) >= 12.0:
        trend_word = "accelerating" if trend_summary.growth_pct > 0 else "softening"
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:momentum",
                priority="Medium" if trend_summary.growth_pct > 0 else "Low",
                category="Trend Shift",
                suggestion=(
                    "Monitor stock levels more frequently over the next 2 weeks."
                    if trend_summary.growth_pct > 0
                    else "Avoid locking in large multi-month purchase commitments while demand cools."
                ),
                reason=(
                    f"Recent 30-day average ({trend_summary.recent_30d_avg:.1f}/day) is {trend_summary.growth_pct:+.1f}% "
                    f"vs. the prior 30 days ({trend_summary.prior_30d_avg:.1f}/day), indicating {trend_word} demand."
                ),
            )
        )

    if forecast_result.active_external_features:
        recs.append(
            PlanningRecommendation(
                rec_id=f"{prefix}:ext_factors",
                priority="Low",
                category="External Signals",
                suggestion="Verify upcoming external factor schedules before finalizing large orders.",
                reason=(
                    "Forecast incorporates active external columns: "
                    f"{', '.join(forecast_result.active_external_features)}."
                ),
            )
        )

    return recs
