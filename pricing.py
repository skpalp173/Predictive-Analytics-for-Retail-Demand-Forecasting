"""Advisory dynamic pricing insights with transparent assumptions and data checks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.analytics import TrendSummary
from src.inventory import InventoryInsight


@dataclass
class PricingInsight:
    current_price: float | None
    price_points_observed: int
    price_min: float | None
    price_max: float | None
    elasticity_status: str
    observed_price_demand_corr: float | None
    observed_log_slope: float | None
    advisory_action: str
    suggested_price_range: str
    assumptions: list[str]
    tradeoffs: list[str]
    disclaimer: str


def analyze_pricing_insights(
    product_df: pd.DataFrame,
    trend_summary: TrendSummary,
    inventory_insight: InventoryInsight,
) -> PricingInsight:
    """Evaluate observed price variation and inventory posture to generate advisory pricing guidance.

    Never claims causal elasticity unless historical data contains meaningful
    price variation and adequate observations; even then, reports it strictly as
    observed correlation/association with explicit assumptions and trade-offs.
    """
    df = product_df.sort_values("date").copy()
    valid_prices = df["unit_price"].dropna()
    valid_prices = valid_prices[valid_prices > 0]

    assumptions = [
        "Advisory only: recommendations rely on observed historical sales and current stock balance.",
        "Assumes competitor pricing, product assortment, and store foot-traffic patterns remain comparable.",
        "Historical correlations do not prove causal price elasticity without controlled pricing experiments.",
    ]
    tradeoffs: list[str] = []

    if valid_prices.empty:
        return PricingInsight(
            current_price=None,
            price_points_observed=0,
            price_min=None,
            price_max=None,
            elasticity_status="Unavailable (No `unit_price` column or positive prices in dataset)",
            observed_price_demand_corr=None,
            observed_log_slope=None,
            advisory_action="No pricing suggestion possible without historical unit prices.",
            suggested_price_range="N/A",
            assumptions=assumptions,
            tradeoffs=["Add a `unit_price` column in your CSV to enable margin and pricing review."],
            disclaimer="Advisory Only — requires valid `unit_price` records.",
        )

    current_price = float(valid_prices.iloc[-1])
    unique_prices = np.sort(valid_prices.round(2).unique())
    n_unique = len(unique_prices)
    price_min = float(unique_prices[0])
    price_max = float(unique_prices[-1])

    # Check whether historical price varies enough to measure correlation
    sub = df.loc[df["unit_price"].notna() & (df["unit_price"] > 0) & (df["units_sold"] > 0)].copy()
    corr_val: float | None = None
    log_slope: float | None = None

    if n_unique < 2 or len(sub) < 20 or float(sub["unit_price"].std()) < 1e-4:
        elasticity_status = (
            f"Insufficient Price Variation ({n_unique} distinct price level(s) observed; "
            "cannot estimate price sensitivity from constant historical prices)"
        )
    else:
        corr_val = round(float(np.corrcoef(sub["unit_price"], sub["units_sold"])[0, 1]), 3)
        x_log = np.log(sub["unit_price"].to_numpy(dtype=float))
        y_log = np.log(sub["units_sold"].to_numpy(dtype=float))
        slope, _ = np.polyfit(x_log, y_log, 1)
        log_slope = round(float(slope), 2)
        if corr_val <= -0.15:
            elasticity_status = (
                f"Observed Negative Price-Volume Association (corr={corr_val:+.2f}, log-log slope={log_slope:+.2f}; "
                "may partly reflect promotional timing rather than pure causal elasticity)"
            )
        elif corr_val >= 0.15:
            elasticity_status = (
                f"Inconclusive / Confounded Positive Association (corr={corr_val:+.2f}; "
                "likely confounded by seasonal peaks or price changes coinciding with higher demand)"
            )
        else:
            elasticity_status = (
                f"Weak Observed Correlation (corr={corr_val:+.2f} across {n_unique} price levels; "
                "insufficient evidence of strong price sensitivity)"
            )

    # Stock- and trend-guided advisory pricing posture
    if inventory_insight.risk_status == "Overstock":
        advisory_action = "Advisory: Evaluate a temporary 8%–12% promotional markdown or bundle."
        low_p = round(current_price * 0.88, 2)
        high_p = round(current_price * 0.92, 2)
        suggested_range = f"${low_p:.2f} – ${high_p:.2f} (vs. current ${current_price:.2f})"
        tradeoffs = [
            "Pro: May accelerate sell-through of excess inventory and reduce holding/carrying costs.",
            "Con: Reduces unit gross margin and could condition regular customers to wait for discounts.",
        ]
    elif inventory_insight.risk_status == "Critical Shortage":
        advisory_action = "Advisory: Hold regular price (avoid discounting) and protect unit margin while restocking."
        suggested_range = f"${current_price:.2f} – ${round(current_price * 1.05, 2):.2f} (hold or slight margin protection)"
        tradeoffs = [
            "Pro: Preserves margin on limited remaining units and avoids accelerating an imminent stockout.",
            "Con: Raising prices too aggressively can hurt customer price perception; restocking remains the primary fix.",
        ]
    elif inventory_insight.risk_status == "Low Stock Warning":
        advisory_action = "Advisory: Maintain current price and pause elective promotions until replenishment arrives."
        suggested_range = f"${current_price:.2f} (hold current price)"
        tradeoffs = [
            "Pro: Keeps demand aligned with forecast while safety stock is rebuilt.",
            "Con: Deferring promotions may slightly slow short-term top-line volume.",
        ]
    elif trend_summary.growth_pct >= 10.0 and inventory_insight.risk_status == "Healthy":
        advisory_action = "Advisory: Demand momentum is strong and stock is healthy; hold price or test a modest 3%–5% margin lift."
        low_p = round(current_price, 2)
        high_p = round(current_price * 1.05, 2)
        suggested_range = f"${low_p:.2f} – ${high_p:.2f}"
        tradeoffs = [
            "Pro: Captures incremental gross margin during strong organic demand.",
            "Con: Small risk of slowing conversion if price-sensitive shoppers switch substitutes.",
        ]
    else:
        advisory_action = "Advisory: Maintain current pricing; demand and inventory posture are balanced."
        suggested_range = f"${current_price:.2f} (no change suggested)"
        tradeoffs = [
            "Pro: Price stability supports predictable repeat purchasing and forecast accuracy.",
            "Con: Leaves potential seasonal price experiments untested.",
        ]

    return PricingInsight(
        current_price=round(current_price, 2),
        price_points_observed=n_unique,
        price_min=round(price_min, 2),
        price_max=round(price_max, 2),
        elasticity_status=elasticity_status,
        observed_price_demand_corr=corr_val,
        observed_log_slope=log_slope,
        advisory_action=advisory_action,
        suggested_price_range=suggested_range,
        assumptions=assumptions,
        tradeoffs=tradeoffs,
        disclaimer="Advisory Only — human pricing approval required; observed patterns are not guaranteed causal elasticity.",
    )
