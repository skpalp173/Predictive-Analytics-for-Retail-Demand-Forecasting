"""Automated tests for the Retail Demand Forecasting prototype pipeline."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.generate_sample_data import generate_sample_dataset
from src.analytics import analyze_seasonality, compute_catalog_summary, compute_trend_series
from src.data_loader import aggregate_all_stores, clean_sales_data, load_raw_csv
from src.external_factors import (
    get_external_factor_statuses,
    merge_external_factors,
    parse_external_factors_csv,
)
from src.features import build_feature_matrix
from src.forecaster import (
    MODEL_HIST_GB,
    MODEL_RANDOM_FOREST,
    compare_product_across_stores,
    train_and_forecast_product,
)
from src.inventory import evaluate_all_products_inventory, evaluate_product_inventory
from src.pricing import analyze_pricing_insights
from src.realtime_sync import (
    apply_sales_updates,
    generate_demo_pos_batch,
    get_realtime_config,
)
from src.recommendations import generate_planning_recommendations
from src.reordering import (
    build_reorder_proposals,
    get_ordering_service_config,
    submit_confirmed_orders,
)


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    csv_path = tmp_path / "sample_test.csv"
    generate_sample_dataset(csv_path, start_date="2025-07-01", num_days=180, seed=7)
    return csv_path


def test_load_and_clean_multi_store_and_anomalies(sample_csv: Path) -> None:
    raw = load_raw_csv(sample_csv)
    cleaned, report = clean_sales_data(raw, is_sample_data=True)

    assert report.is_sample_data is True
    assert report.is_multi_store is True
    assert report.num_stores == 3
    assert report.num_products == 6
    assert report.invalid_date_rows == 1
    assert report.missing_product_id_rows == 1
    assert report.missing_store_id_rows == 1
    assert report.negative_units_rows == 12
    assert report.missing_units_imputed >= 24
    assert report.duplicate_rows_merged == 6
    assert cleaned["units_sold"].isna().sum() == 0
    assert (cleaned["units_sold"] >= 0).all()


def test_single_store_backward_compatibility() -> None:
    single_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=30, freq="D").strftime("%Y-%m-%d"),
            "product_id": ["SKU-1"] * 30,
            "units_sold": np.arange(10, 40),
        }
    )
    cleaned, report = clean_sales_data(single_df)
    assert report.num_stores == 1
    assert report.is_multi_store is False
    assert (cleaned["store_id"] == "STORE-DEFAULT").all()


def test_clean_sales_rejects_invalid_inputs() -> None:
    bad_df = pd.DataFrame({"date": ["2026-01-01"], "product_id": ["SKU-1"]})
    with pytest.raises(ValueError, match="missing required column"):
        clean_sales_data(bad_df)

    empty_df = pd.DataFrame(columns=["date", "product_id", "units_sold"])
    with pytest.raises(ValueError, match="no data rows"):
        clean_sales_data(empty_df)

    neg_df = pd.DataFrame(
        {"date": ["2026-01-01"], "product_id": ["SKU-1"], "units_sold": [-5]}
    )
    with pytest.raises(ValueError, match="negative `units_sold`"):
        clean_sales_data(neg_df)


def test_trend_seasonality_and_store_aggregation(sample_csv: Path) -> None:
    raw = load_raw_csv(sample_csv)
    cleaned, _ = clean_sales_data(raw, is_sample_data=True)
    catalog = compute_catalog_summary(cleaned)
    assert len(catalog) == 18  # 3 stores * 6 products

    agg_df = aggregate_all_stores(cleaned)
    assert (agg_df["store_id"] == "ALL_STORES").all()

    sku_df = agg_df[agg_df["product_id"] == "SKU-105"]
    trend_df, trend_summary = compute_trend_series(sku_df)
    assert "rolling_7d" in trend_df.columns
    assert trend_summary.history_days == 180

    seasonality = analyze_seasonality(sku_df)
    assert len(seasonality.dow_profile) == 7
    assert seasonality.weekend_lift_pct > 10.0


def test_forecasting_and_multi_store_comparison(sample_csv: Path) -> None:
    raw = load_raw_csv(sample_csv)
    cleaned, _ = clean_sales_data(raw, is_sample_data=True)
    str1_sku = cleaned[(cleaned["store_id"] == "STR-01") & (cleaned["product_id"] == "SKU-101")]

    feat_df, feature_cols = build_feature_matrix(str1_sku)
    assert len(feature_cols) >= 18
    assert not feat_df[feature_cols].isna().any().any()

    res = train_and_forecast_product(str1_sku, horizon_days=21, model_name=MODEL_RANDOM_FOREST)
    assert len(res.forecast_df) == 21
    assert (res.forecast_df["predicted_units"] >= 0).all()
    assert (res.forecast_df["lower_bound"] <= res.forecast_df["predicted_units"]).all()
    assert (res.forecast_df["predicted_units"] <= res.forecast_df["upper_bound"]).all()

    res_gb = train_and_forecast_product(str1_sku, horizon_days=7, model_name=MODEL_HIST_GB)
    assert len(res_gb.forecast_df) == 7

    summary_df, daily_df = compare_product_across_stores(cleaned, "SKU-101", horizon_days=14)
    assert len(summary_df) == 3
    assert set(summary_df["store_id"]) == {"STR-01", "STR-02", "STR-03"}
    assert len(daily_df) == 42  # 3 stores * 14 days


def test_external_factors_disabled_and_csv_merge(sample_csv: Path) -> None:
    statuses = get_external_factor_statuses([])
    assert all(s.status == "Disabled" for s in statuses)

    raw = load_raw_csv(sample_csv)
    cleaned, _ = clean_sales_data(raw, is_sample_data=True)
    str1_sku = cleaned[(cleaned["store_id"] == "STR-01") & (cleaned["product_id"] == "SKU-101")]

    ext_csv = pd.DataFrame(
        {
            "date": pd.date_range("2025-07-01", periods=190, freq="D").strftime("%Y-%m-%d"),
            "temp_c": np.linspace(15.0, 30.0, 190),
            "is_holiday": [1 if i % 30 == 0 else 0 for i in range(190)],
        }
    ).to_csv(index=False).encode("utf-8")

    ext_df = parse_external_factors_csv(BytesIO(ext_csv))
    merged_df, active_cols = merge_external_factors(str1_sku, ext_df)
    assert set(active_cols) == {"temp_c", "is_holiday"}

    res = train_and_forecast_product(
        merged_df,
        horizon_days=7,
        future_external_df=ext_df,
    )
    assert set(res.active_external_features) == {"temp_c", "is_holiday"}


def test_realtime_demo_sync_and_unconfigured_check(sample_csv: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETAIL_POS_API_URL", raising=False)
    rt_cfg = get_realtime_config()
    assert rt_cfg.is_configured is False

    raw = load_raw_csv(sample_csv)
    cleaned, report1 = clean_sales_data(raw, is_sample_data=True)
    demo_batch = generate_demo_pos_batch(cleaned, num_days=2, seed=11)
    assert (demo_batch["data_source"] == "DEMO_REALTIME_SIMULATED").all()

    updated_df, report2 = apply_sales_updates(cleaned, demo_batch, preserve_sample_flag=True)
    assert report2.date_max > report1.date_max
    assert len(updated_df) > len(cleaned)


def test_recommendations_reordering_and_pricing(sample_csv: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETAIL_ORDER_API_URL", raising=False)
    ord_cfg = get_ordering_service_config()
    assert ord_cfg.is_configured is False

    raw = load_raw_csv(sample_csv)
    cleaned, _ = clean_sales_data(raw, is_sample_data=True)
    str3_earbuds = cleaned[(cleaned["store_id"] == "STR-03") & (cleaned["product_id"] == "SKU-103")]

    _, trend_summary = compute_trend_series(str3_earbuds)
    seasonality = analyze_seasonality(str3_earbuds)
    fc_res = train_and_forecast_product(str3_earbuds, horizon_days=30)
    inv_insight = evaluate_product_inventory(str3_earbuds, fc_res.forecast_df)

    recs = generate_planning_recommendations(str3_earbuds, trend_summary, seasonality, fc_res, inv_insight)
    assert len(recs) >= 1
    assert all(r.reason for r in recs)

    watchlist = evaluate_all_products_inventory(
        cleaned[cleaned["store_id"] == "STR-03"], horizon_days=30
    )
    proposals = build_reorder_proposals(watchlist, case_pack_size=5, min_order_qty=10)
    assert not proposals.empty

    with pytest.raises(ValueError, match="Explicit user confirmation is required"):
        submit_confirmed_orders(proposals, confirmed_by_user=False)

    receipt = submit_confirmed_orders(proposals, confirmed_by_user=True, config=ord_cfg)
    assert str(receipt["order_reference"]).startswith("SIM-PO-")
    assert "Simulated Mode" in str(receipt["mode"])

    # Pricing insights on constant-price series should honestly report insufficient variation
    const_df = str3_earbuds.copy()
    const_df["unit_price"] = 79.50
    pricing_const = analyze_pricing_insights(const_df, trend_summary, inv_insight)
    assert "Insufficient Price Variation" in pricing_const.elasticity_status
    assert len(pricing_const.assumptions) >= 2
    assert len(pricing_const.tradeoffs) >= 1
