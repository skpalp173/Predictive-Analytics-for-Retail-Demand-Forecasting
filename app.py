"""Interactive Streamlit dashboard for Predictive Analytics for Retail Demand Forecasting."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import (
    analyze_seasonality,
    compute_catalog_summary,
    compute_trend_series,
)
from src.data_loader import (
    SCHEMA_GUIDE,
    aggregate_all_stores,
    clean_sales_data,
    load_raw_csv,
)
from src.external_factors import (
    EXTERNAL_INTEGRATION_SPECS,
    fetch_configured_external_factors,
    get_external_factor_statuses,
    merge_external_factors,
    parse_external_factors_csv,
)
from src.features import FEATURE_DESCRIPTIONS, build_feature_matrix
from src.forecaster import (
    HAS_XGBOOST,
    available_models,
    compare_product_across_stores,
    train_and_forecast_product,
)
from src.inventory import (
    evaluate_all_products_inventory,
    evaluate_product_inventory,
)
from src.pricing import analyze_pricing_insights
from src.realtime_sync import (
    apply_sales_updates,
    fetch_live_sales_updates,
    generate_demo_pos_batch,
    get_realtime_config,
)
from src.recommendations import generate_planning_recommendations
from src.reordering import (
    build_reorder_proposals,
    get_ordering_service_config,
    submit_confirmed_orders,
)


SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "sample_retail_sales.csv"

st.set_page_config(
    page_title="Retail Demand Forecasting Prototype",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_and_clean_from_path(path_str: str, is_sample: bool):
    raw_df = load_raw_csv(path_str)
    return clean_sales_data(raw_df, is_sample_data=is_sample)


@st.cache_data(show_spinner=False)
def load_and_clean_from_bytes(file_bytes: bytes):
    from io import BytesIO

    raw_df = load_raw_csv(BytesIO(file_bytes))
    return clean_sales_data(raw_df, is_sample_data=False)


@st.cache_data(show_spinner=False)
def cached_product_forecast(
    product_df: pd.DataFrame,
    horizon_days: int,
    model_name: str,
    future_external_df: pd.DataFrame | None = None,
):
    return train_and_forecast_product(
        product_df=product_df,
        horizon_days=horizon_days,
        model_name=model_name,
        future_external_df=future_external_df,
    )


@st.cache_data(show_spinner=False)
def cached_store_comparison(
    cleaned_df: pd.DataFrame,
    product_id: str,
    horizon_days: int,
    model_name: str,
    future_external_df: pd.DataFrame | None = None,
):
    return compare_product_across_stores(
        cleaned_df=cleaned_df,
        product_id=product_id,
        horizon_days=horizon_days,
        model_name=model_name,
        future_external_df=future_external_df,
    )


@st.cache_data(show_spinner=False)
def cached_portfolio_inventory(
    cleaned_df: pd.DataFrame,
    horizon_days: int,
    model_name: str,
    lead_time_days: int,
    safety_stock_days: int,
    future_external_df: pd.DataFrame | None = None,
):
    return evaluate_all_products_inventory(
        cleaned_df=cleaned_df,
        horizon_days=horizon_days,
        model_name=model_name,
        lead_time_days=lead_time_days,
        safety_stock_days=safety_stock_days,
        future_external_df=future_external_df,
    )


def _status_badge_color(status: str) -> str:
    return {
        "Critical Shortage": "#d93025",
        "Low Stock Warning": "#e37400",
        "Healthy": "#1e8e3e",
        "Overstock": "#1a73e8",
        "Unknown Stock": "#5f6368",
    }.get(status, "#5f6368")


def _init_session_state() -> None:
    defaults = {
        "realtime_updates": None,
        "realtime_mode_label": None,
        "realtime_source_signature": None,
        "external_endpoint_df": None,
        "external_endpoint_msgs": [],
        "rec_decisions": {},
        "order_log": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    _init_session_state()

    st.title("📈 Predictive Analytics for Retail Demand Forecasting")
    st.caption(
        "Multi-store demand forecasting prototype with trend & seasonality analytics, "
        "configurable real-time & external-factor layers, planning recommendations, "
        "advisory pricing insights, and human-confirmed reordering."
    )

    rt_config = get_realtime_config()
    order_config = get_ordering_service_config()

    # Sidebar: data source & global controls
    with st.sidebar:
        st.header("1. Data & Model Controls")
        data_mode = st.radio(
            "Data Source",
            options=[
                "Sample Retail Dataset (Illustrative)",
                "Upload Custom CSV",
            ],
            index=0,
        )

        uploaded_file = None
        if data_mode == "Upload Custom CSV":
            uploaded_file = st.file_uploader(
                "Upload Retail Sales CSV",
                type=["csv"],
                help="Required: date, product_id, units_sold. Optional: store_id, store_name, product_name, category, unit_price, current_stock, is_promo.",
            )

        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                label="Download Sample CSV",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="sample_retail_sales.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()

    # Load and clean base sales data
    try:
        if data_mode == "Upload Custom CSV" and uploaded_file is not None:
            base_sig = f"upload:{uploaded_file.name}:{len(uploaded_file.getvalue())}"
            cleaned_df, cleaning_report = load_and_clean_from_bytes(uploaded_file.getvalue())
            source_label = f"Uploaded file: `{uploaded_file.name}`"
        else:
            if data_mode == "Upload Custom CSV":
                st.warning(
                    "No CSV file uploaded yet — showing the **illustrative sample dataset** below "
                    "until you upload your own file in the sidebar."
                )
            if not SAMPLE_CSV_PATH.exists():
                st.error(
                    f"Sample dataset not found at `{SAMPLE_CSV_PATH}`. "
                    "Run `python scripts/generate_sample_data.py` or upload a CSV."
                )
                return
            base_sig = f"sample:{SAMPLE_CSV_PATH.stat().st_mtime_ns}"
            cleaned_df, cleaning_report = load_and_clean_from_path(
                str(SAMPLE_CSV_PATH), is_sample=True
            )
            source_label = "Bundled sample dataset (`data/sample_retail_sales.csv`)"
    except Exception as exc:
        st.error(f"**CSV Validation Error:** {exc}")
        st.markdown("#### Required & Optional CSV Columns")
        st.dataframe(pd.DataFrame(SCHEMA_GUIDE), width="stretch", hide_index=True)
        return

    # Clear real-time buffer if base dataset changed
    if st.session_state["realtime_source_signature"] != base_sig:
        st.session_state["realtime_source_signature"] = base_sig
        st.session_state["realtime_updates"] = None
        st.session_state["realtime_mode_label"] = None

    # Apply any incremental real-time / simulated POS batch stored in session
    if st.session_state["realtime_updates"] is not None:
        cleaned_df, cleaning_report = apply_sales_updates(
            existing_cleaned_df=cleaned_df,
            incoming_raw_df=st.session_state["realtime_updates"],
            preserve_sample_flag=cleaning_report.is_sample_data,
        )

    # Sidebar: optional external factors CSV + store/product/model controls
    ext_df = None
    ext_source_note = None
    with st.sidebar:
        with st.expander("Optional: External Factors CSV", expanded=False):
            ext_upload = st.file_uploader(
                "Upload Weather / Holidays / Macro CSV",
                type=["csv"],
                key="external_factors_uploader",
                help="Requires `date` and at least one of: temp_c, precipitation_mm, is_holiday, macro_index.",
            )
            if ext_upload is not None:
                try:
                    ext_df = parse_external_factors_csv(ext_upload.getvalue())
                    ext_source_note = f"Uploaded CSV (`{ext_upload.name}`, {len(ext_df)} rows)"
                except Exception as exc:
                    st.error(f"External CSV error: {exc}")
            elif st.session_state["external_endpoint_df"] is not None:
                ext_df = st.session_state["external_endpoint_df"]
                ext_source_note = "Configured HTTP Endpoint"

    cleaned_df, active_ext_cols = merge_external_factors(cleaned_df, ext_df)
    ext_statuses = get_external_factor_statuses(active_ext_cols)

    # Top banners for data & integration transparency
    if cleaning_report.is_sample_data:
        st.info(
            "**Illustrative Sample Data Active:** The loaded multi-store dataset contains synthetic "
            "retail sales, prices, and stock numbers created solely to demonstrate this prototype. "
            "Upload your own CSV in the sidebar to analyze real store data."
        )
    else:
        st.success(f"Loaded and cleaned custom dataset — {source_label}")

    if st.session_state["realtime_mode_label"]:
        st.warning(
            f"**Incremental Sales Update Active:** {st.session_state['realtime_mode_label']} "
            f"(dataset now spans `{cleaning_report.date_min}` through `{cleaning_report.date_max}`)."
        )

    # Store & Product selectors in sidebar
    store_options_df = (
        cleaned_df[["store_id", "store_name"]]
        .drop_duplicates()
        .sort_values("store_id")
    )
    store_labels: dict[str, str] = {}
    if cleaning_report.is_multi_store:
        store_labels["ALL_STORES"] = "All Stores (Aggregated Network View)"
    for _, row in store_options_df.iterrows():
        store_labels[str(row["store_id"])] = f"{row['store_id']} — {row['store_name']}"

    with st.sidebar:
        selected_store = st.selectbox(
            "Select Store",
            options=list(store_labels.keys()),
            format_func=lambda sid: store_labels[sid],
        )

    if selected_store == "ALL_STORES":
        scoped_df = aggregate_all_stores(cleaned_df)
        scoped_df, active_ext_cols = merge_external_factors(scoped_df, ext_df)
    else:
        scoped_df = cleaned_df[cleaned_df["store_id"] == selected_store].copy()

    product_options = (
        scoped_df[["product_id", "product_name"]]
        .drop_duplicates()
        .sort_values("product_id")
    )
    product_labels = {
        str(row["product_id"]): f"{row['product_id']} — {row['product_name']}"
        for _, row in product_options.iterrows()
    }
    product_ids = list(product_labels.keys())

    with st.sidebar:
        selected_pid = st.selectbox(
            "Select Product (SKU)",
            options=product_ids,
            format_func=lambda pid: product_labels[pid],
        )
        horizon_days = st.slider(
            "Forecast Period (Days)",
            min_value=7,
            max_value=90,
            value=30,
            step=1,
        )
        model_choices = available_models()
        selected_model = st.selectbox(
            "Forecasting Model",
            options=model_choices,
            index=0,
            help="Random Forest is the core prototype model. HistGradientBoosting is an optional Scikit-learn comparison.",
        )
        if not HAS_XGBOOST:
            st.caption(
                "Optional: `xgboost` is not installed, so XGBoost is hidden. "
                "Install `xgboost` to enable it."
            )

        st.subheader("Inventory Thresholds")
        lead_time_days = st.number_input(
            "Supplier Lead Time (Days)",
            min_value=1,
            max_value=60,
            value=7,
        )
        safety_stock_days = st.number_input(
            "Safety Stock Buffer (Days)",
            min_value=0,
            max_value=45,
            value=5,
        )

        st.divider()
        rt_badge = (
            f"Configured ({rt_config.masked_endpoint})"
            if rt_config.is_configured
            else ("Demo Mode Active" if st.session_state["realtime_mode_label"] else "Not Configured (Demo Available)")
        )
        ord_badge = (
            f"Live API ({order_config.masked_endpoint})"
            if order_config.is_configured
            else "Simulated Mode (No ERP Configured)"
        )
        ext_badge = (
            f"Active ({', '.join(active_ext_cols)})"
            if active_ext_cols
            else "Disabled (No Source / Credentials)"
        )
        st.markdown(
            "**Integration Status**\n"
            f"- Real-Time POS: `{rt_badge}`\n"
            f"- Ordering Service: `{ord_badge}`\n"
            f"- External Factors: `{ext_badge}`"
        )

    product_df = scoped_df[scoped_df["product_id"] == selected_pid].sort_values("date").copy()
    product_name = str(product_df["product_name"].iloc[0])
    store_display_name = store_labels[selected_store]

    # Core analytics, forecast, inventory, recommendations, and pricing computations
    trend_df, trend_summary = compute_trend_series(product_df)
    seasonality = analyze_seasonality(product_df)

    try:
        forecast_result = cached_product_forecast(
            product_df=product_df,
            horizon_days=horizon_days,
            model_name=selected_model,
            future_external_df=ext_df,
        )
    except ValueError as exc:
        st.error(f"Forecasting failed for {selected_pid} ({selected_store}): {exc}")
        return

    inventory_insight = evaluate_product_inventory(
        product_df=product_df,
        forecast_df=forecast_result.forecast_df,
        lead_time_days=int(lead_time_days),
        safety_stock_days=int(safety_stock_days),
    )
    recommendations = generate_planning_recommendations(
        product_df=product_df,
        trend_summary=trend_summary,
        seasonality=seasonality,
        forecast_result=forecast_result,
        inventory_insight=inventory_insight,
    )
    pricing_insight = analyze_pricing_insights(
        product_df=product_df,
        trend_summary=trend_summary,
        inventory_insight=inventory_insight,
    )

    # Top-level executive KPI strip
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric(
        "Historical Avg Daily Sales",
        f"{trend_summary.avg_daily_units:.1f} units/day",
        delta=f"{trend_summary.growth_pct:+.1f}% vs prior 30d",
    )
    kpi2.metric(
        f"{horizon_days}-Day Forecast Demand",
        f"{inventory_insight.forecast_total_demand:,.0f} units",
        delta=f"{inventory_insight.forecast_avg_daily:.1f} units/day",
    )
    stock_display = (
        f"{inventory_insight.current_stock:,.0f} units"
        if inventory_insight.current_stock is not None
        else "N/A"
    )
    cover_display = (
        f"{inventory_insight.days_of_stock_cover:.1f} days cover"
        if inventory_insight.days_of_stock_cover is not None
        else "Stock missing"
    )
    kpi3.metric("Current Stock on Hand", stock_display, delta=cover_display, delta_color="off")
    kpi4.metric(
        "Inventory Risk Status",
        inventory_insight.risk_status,
        delta=(
            f"Gap: {inventory_insight.projected_gap:+.0f} units"
            if inventory_insight.projected_gap is not None
            else None
        ),
        delta_color="normal" if (inventory_insight.projected_gap or 0) >= 0 else "inverse",
    )
    kpi5.metric(
        "Holdout Test Accuracy",
        f"MAE {forecast_result.metrics.mae:.2f}",
        delta=f"sMAPE {forecast_result.metrics.smape_pct:.1f}%",
        delta_color="off",
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1–2. Data, Cleaning & Integrations",
            "3–4. Trends & Seasonality",
            "5–7. Features, Model & Stores",
            "8–10. Forecast, AI & Reordering",
            "Pricing Insights & System Status",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Data Cleaning, Multi-Store Catalog, Real-Time & External Factors
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Step 1 & Step 2: Data Collection, Validation, and Cleaning")
        st.write(
            f"Source: {source_label} | Date Range: **{cleaning_report.date_min}** to "
            f"**{cleaning_report.date_max}** | Stores: **{cleaning_report.num_stores}** | "
            f"Products: **{cleaning_report.num_products}**"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw CSV Rows", f"{cleaning_report.raw_rows:,}")
        c2.metric("Cleaned Daily Rows", f"{cleaning_report.cleaned_rows:,}")
        c3.metric(
            "Invalid Rows Removed",
            f"{cleaning_report.invalid_date_rows + cleaning_report.missing_product_id_rows + cleaning_report.missing_store_id_rows + cleaning_report.negative_units_rows:,}",
        )
        c4.metric(
            "Imputed / Filled Cells",
            f"{cleaning_report.missing_units_imputed + cleaning_report.calendar_gaps_filled + cleaning_report.missing_stock_filled:,}",
        )

        with st.expander("View Detailed Cleaning Audit Report", expanded=False):
            audit_rows = [
                ("Unparseable dates dropped", cleaning_report.invalid_date_rows),
                ("Missing product_id rows dropped", cleaning_report.missing_product_id_rows),
                ("Missing store_id rows dropped", cleaning_report.missing_store_id_rows),
                ("Negative/invalid units_sold rows dropped", cleaning_report.negative_units_rows),
                ("Missing units_sold imputed (store-product median)", cleaning_report.missing_units_imputed),
                ("Duplicate (store_id, product_id, date) rows merged", cleaning_report.duplicate_rows_merged),
                ("Missing calendar days filled with 0 units", cleaning_report.calendar_gaps_filled),
                ("Missing current_stock values carried forward/back", cleaning_report.missing_stock_filled),
            ]
            st.dataframe(
                pd.DataFrame(audit_rows, columns=["Cleaning Rule Applied", "Row / Cell Count"]),
                width="stretch",
                hide_index=True,
            )

        with st.expander("View CSV Input Columns Guide (Required & Optional)", expanded=False):
            st.write(
                "Upload a UTF-8 CSV containing at least `date`, `product_id`, and `units_sold`. "
                "Include `store_id` (and optional `store_name`) for multi-store forecasting; "
                "omitted single-store files default to `STORE-DEFAULT`."
            )
            st.dataframe(pd.DataFrame(SCHEMA_GUIDE), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Real-Time Sales Integration (Configurable / Demo Mode)")
        rt_col1, rt_col2 = st.columns([1.3, 1.0])
        with rt_col1:
            if rt_config.is_configured:
                st.success(
                    f"**Live POS Endpoint Configured:** `{rt_config.masked_endpoint}` "
                    f"({'API key set' if rt_config.api_key_configured else 'no API key set'})."
                )
                if st.button("Fetch Live Sales Updates", type="primary"):
                    try:
                        live_df = fetch_live_sales_updates(rt_config)
                        existing_updates = st.session_state["realtime_updates"]
                        st.session_state["realtime_updates"] = (
                            pd.concat([existing_updates, live_df], ignore_index=True)
                            if existing_updates is not None
                            else live_df
                        )
                        st.session_state["realtime_mode_label"] = (
                            f"Live POS fetch ({len(live_df)} records from {rt_config.masked_endpoint})"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Live POS fetch failed: {exc}")
            else:
                st.info(
                    "**Live POS Endpoint Not Configured:** No `RETAIL_POS_API_URL` environment variable "
                    "is set, so live streaming is disabled. You can test the incremental ingestion "
                    "pipeline below using **Demo Mode (Simulated POS Batch)**."
                )

            demo_days = st.selectbox("Simulated Batch Size", options=[1, 3, 7], index=0)
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Simulate Incoming POS Batch (Demo)", width="stretch"):
                    demo_batch = generate_demo_pos_batch(cleaned_df, num_days=int(demo_days))
                    existing_updates = st.session_state["realtime_updates"]
                    st.session_state["realtime_updates"] = (
                        pd.concat([existing_updates, demo_batch], ignore_index=True)
                        if existing_updates is not None
                        else demo_batch
                    )
                    st.session_state["realtime_mode_label"] = (
                        f"DEMO / SIMULATED +{demo_days} day(s) POS batch ({len(demo_batch)} rows)"
                    )
                    st.rerun()
            with b2:
                if st.button(
                    "Reset Incremental Updates",
                    disabled=st.session_state["realtime_updates"] is None,
                    width="stretch",
                ):
                    st.session_state["realtime_updates"] = None
                    st.session_state["realtime_mode_label"] = None
                    st.rerun()

        with rt_col2:
            with st.expander("How to Connect a Real POS / ERP Sales Source", expanded=True):
                st.markdown(
                    """
                    1. Set environment variables before starting Streamlit (never commit secrets in code):
                       - `RETAIL_POS_API_URL`: HTTPS endpoint returning a JSON list (or `{"records": [...]}`)
                       - `RETAIL_POS_API_KEY`: Optional Bearer token for `Authorization: Bearer <token>`
                    2. Each JSON record must include `date`, `product_id`, and `units_sold`
                       (plus optional `store_id`, `current_stock`, `unit_price`, `is_promo`).
                    3. Click **Fetch Live Sales Updates** to validate, clean, and merge new records.
                    """
                )

        st.divider()
        st.subheader("External-Factor Integration (Weather, Holidays, Macroeconomic)")
        ext_status_rows = [
            {
                "Factor Group": s.factor_group,
                "Status": s.status,
                "Details": s.details,
            }
            for s in ext_statuses
        ]
        st.dataframe(pd.DataFrame(ext_status_rows), width="stretch", hide_index=True)
        if ext_source_note:
            st.success(f"External factors active from: {ext_source_note} — columns: `{', '.join(active_ext_cols)}`")

        if any(s.env_configured for s in ext_statuses):
            if st.button("Load External Factors from Configured Endpoints"):
                fetched_df, msgs = fetch_configured_external_factors()
                st.session_state["external_endpoint_df"] = fetched_df
                st.session_state["external_endpoint_msgs"] = msgs
                st.rerun()

        for msg in st.session_state.get("external_endpoint_msgs", []):
            st.caption(msg)

        with st.expander("Required Inputs & Environment Variables for External Factors", expanded=False):
            st.dataframe(pd.DataFrame(EXTERNAL_INTEGRATION_SPECS), width="stretch", hide_index=True)

        st.divider()
        st.subheader(f"Catalog Overview — {store_display_name}")
        catalog_df = compute_catalog_summary(scoped_df)
        st.dataframe(catalog_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: Trends & Seasonality
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(
            f"Step 3: Historical Demand Trend — {product_name} ({selected_pid}) | {store_display_name}"
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("History Span", f"{trend_summary.history_days} days")
        t2.metric("Total Units Sold", f"{trend_summary.total_units:,.0f}")
        t3.metric("Recent 30d Avg", f"{trend_summary.recent_30d_avg:.2f} /day")
        t4.metric(
            "Trend Direction",
            trend_summary.trend_direction,
            delta=f"{trend_summary.trend_slope_per_day:+.3f} units/day",
        )

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["units_sold"],
                mode="lines",
                name="Daily Units Sold",
                line=dict(color="rgba(100, 149, 237, 0.35)", width=1.2),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["rolling_7d"],
                mode="lines",
                name="7-Day Rolling Avg",
                line=dict(color="#1a73e8", width=2.2),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["rolling_30d"],
                mode="lines",
                name="30-Day Rolling Avg",
                line=dict(color="#e37400", width=2.4),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["linear_trend"],
                mode="lines",
                name="Linear Trendline",
                line=dict(color="#34a853", width=2, dash="dash"),
            )
        )
        fig_trend.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis_title="Date",
            yaxis_title="Units Sold",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, width="stretch")

        st.subheader("Step 4: Seasonality Analysis")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Peak Day of Week", seasonality.peak_day, delta=f"Lowest: {seasonality.trough_day}", delta_color="off")
        s2.metric("Weekend vs Weekday Lift", f"{seasonality.weekend_lift_pct:+.1f}%")
        s3.metric("Peak Month", seasonality.peak_month, delta=f"Lowest: {seasonality.trough_month}", delta_color="off")
        s4.metric("Weekly Seasonal Strength", f"{seasonality.weekly_seasonal_strength:.2f} (0–1)")

        col_dow, col_mon = st.columns(2)
        with col_dow:
            fig_dow = px.bar(
                seasonality.dow_profile,
                x="day_name",
                y="seasonal_index",
                text=seasonality.dow_profile["avg_units"].round(1),
                title="Day-of-Week Seasonal Index (1.0 = Product Average)",
                color="seasonal_index",
                color_continuous_scale="Blues",
            )
            fig_dow.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_dow.update_layout(height=330, showlegend=False, coloraxis_showscale=False)
            fig_dow.update_traces(textposition="outside")
            st.plotly_chart(fig_dow, width="stretch")

        with col_mon:
            fig_mon = px.bar(
                seasonality.month_profile,
                x="month_name",
                y="seasonal_index",
                text=seasonality.month_profile["avg_units"].round(1),
                title="Monthly Seasonal Index (1.0 = Product Average)",
                color="seasonal_index",
                color_continuous_scale="Teal",
            )
            fig_mon.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_mon.update_layout(height=330, showlegend=False, coloraxis_showscale=False)
            fig_mon.update_traces(textposition="outside")
            st.plotly_chart(fig_mon, width="stretch")

        with st.expander("View Additive Decomposition (Trend + Weekly Seasonal + Residual)"):
            decomp = seasonality.decomposition
            fig_dec = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                subplot_titles=("Smoothed Trend (28-day centered)", "Day-of-Week Seasonal Effect", "Residual Noise"),
                vertical_spacing=0.08,
            )
            fig_dec.add_trace(go.Scatter(x=decomp["date"], y=decomp["trend"], name="Trend", line=dict(color="#1a73e8")), row=1, col=1)
            fig_dec.add_trace(go.Scatter(x=decomp["date"], y=decomp["seasonal"], name="Seasonal", line=dict(color="#1e8e3e")), row=2, col=1)
            fig_dec.add_trace(go.Scatter(x=decomp["date"], y=decomp["residual"], name="Residual", line=dict(color="#5f6368", width=1)), row=3, col=1)
            fig_dec.update_layout(height=500, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_dec, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: Features, Model Evaluation & Multi-Store Comparison
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Step 5: Engineered Forecasting Features")
        feature_matrix, used_features = build_feature_matrix(product_df)
        ext_note = (
            f" (including active external factors: `{', '.join(forecast_result.active_external_features)}`)"
            if forecast_result.active_external_features
            else " (external factors currently disabled)"
        )
        st.write(
            f"Constructed **{len(used_features)} causal features** for `{selected_pid}` at "
            f"**{store_display_name}** across **{len(feature_matrix)}** training/validation rows{ext_note}."
        )

        feat_desc_df = pd.DataFrame(
            [
                {
                    "Feature": col,
                    "Role / Description": FEATURE_DESCRIPTIONS.get(col, "Engineered input feature"),
                }
                for col in used_features
            ]
        )
        col_f1, col_f2 = st.columns([1.1, 1.2])
        with col_f1:
            st.dataframe(feat_desc_df, width="stretch", hide_index=True, height=340)
        with col_f2:
            st.markdown("**Feature Importance (Trained Model)**")
            top_fi = forecast_result.feature_importance.head(12).sort_values("importance", ascending=True)
            fig_fi = px.bar(
                top_fi,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Viridis",
            )
            fig_fi.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_title="Relative Importance",
            )
            st.plotly_chart(fig_fi, width="stretch")

        st.subheader(f"Step 6: Model Training & Chronological Validation ({forecast_result.model_name})")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Train Rows", forecast_result.metrics.train_samples)
        m2.metric("Holdout Test Rows", forecast_result.metrics.test_samples)
        m3.metric("Test MAE", f"{forecast_result.metrics.mae:.2f} units")
        m4.metric("Test RMSE", f"{forecast_result.metrics.rmse:.2f} units")
        m5.metric("Test sMAPE / R²", f"{forecast_result.metrics.smape_pct:.1f}% | {forecast_result.metrics.r2:.2f}")

        bt = forecast_result.backtest_df
        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(x=bt["date"], y=bt["actual_units"], mode="lines+markers", name="Actual Sales", line=dict(color="#1a73e8", width=2))
        )
        fig_bt.add_trace(
            go.Scatter(x=bt["date"], y=bt["predicted_units"], mode="lines+markers", name="Model Holdout Prediction", line=dict(color="#e37400", width=2, dash="dot"))
        )
        fig_bt.update_layout(
            title="Chronological Holdout Validation (Actual vs. Predicted)",
            height=330,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis_title="Units Sold",
        )
        st.plotly_chart(fig_bt, width="stretch")

        if forecast_result.warnings:
            st.subheader("Step 7: Model Assumptions & Data Caveats")
            for w in forecast_result.warnings:
                st.warning(w)

        if cleaning_report.is_multi_store:
            st.divider()
            st.subheader(f"Multi-Store Comparison — {product_name} ({selected_pid})")
            store_summary_df, store_daily_df = cached_store_comparison(
                cleaned_df=cleaned_df,
                product_id=selected_pid,
                horizon_days=horizon_days,
                model_name=selected_model,
                future_external_df=ext_df,
            )
            if not store_summary_df.empty:
                st.dataframe(store_summary_df, width="stretch", hide_index=True)
                sc1, sc2 = st.columns(2)
                with sc1:
                    fig_sdaily = px.line(
                        store_daily_df,
                        x="date",
                        y="predicted_units",
                        color="store_name",
                        title=f"{horizon_days}-Day Daily Forecast by Store",
                    )
                    fig_sdaily.update_layout(height=320, hovermode="x unified", yaxis_title="Forecasted Units")
                    st.plotly_chart(fig_sdaily, width="stretch")
                with sc2:
                    melted = store_summary_df.melt(
                        id_vars=["store_name"],
                        value_vars=["current_stock", "forecast_total_demand"],
                        var_name="Metric",
                        value_name="Units",
                    )
                    fig_sbar = px.bar(
                        melted,
                        x="store_name",
                        y="Units",
                        color="Metric",
                        barmode="group",
                        title="Store Stock on Hand vs. Forecast Demand",
                    )
                    fig_sbar.update_layout(height=320)
                    st.plotly_chart(fig_sbar, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: Forecast Visualization, AI Recommendations & Automated Reordering
    # ------------------------------------------------------------------
    with tab4:
        st.subheader(
            f"Step 8: {horizon_days}-Day Demand Forecast — {product_name} ({selected_pid}) | {store_display_name}"
        )
        history_window = st.select_slider(
            "Historical Window Displayed Alongside Forecast",
            options=[30, 60, 90, 180, len(product_df)],
            value=min(90, len(product_df)),
        )
        recent_hist = product_df.tail(int(history_window))
        fdf = forecast_result.forecast_df

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=recent_hist["date"],
                y=recent_hist["units_sold"],
                mode="lines",
                name="Historical Units Sold",
                line=dict(color="#1a73e8", width=2),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=pd.concat([fdf["date"], fdf["date"][::-1]]),
                y=pd.concat([fdf["upper_bound"], fdf["lower_bound"][::-1]]),
                fill="toself",
                fillcolor="rgba(227, 116, 0, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Approx. 80% Uncertainty Band",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=fdf["date"],
                y=fdf["predicted_units"],
                mode="lines+markers",
                name=f"Forecast ({selected_model})",
                line=dict(color="#e37400", width=2.5),
                marker=dict(size=5),
            )
        )
        fig_fc.update_layout(
            height=400,
            hovermode="x unified",
            xaxis_title="Date",
            yaxis_title="Units Sold / Forecasted",
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_fc, width="stretch")

        st.subheader("Step 9: Product Inventory Insight & Shortage Assessment")
        inv_col1, inv_col2 = st.columns([1.2, 1.0])

        with inv_col1:
            badge_color = _status_badge_color(inventory_insight.risk_status)
            st.markdown(
                f"<div style='padding:12px 16px; border-left:6px solid {badge_color}; "
                f"background-color:rgba(128,128,128,0.08); border-radius:4px;'>"
                f"<strong>Status: {inventory_insight.risk_status}</strong><br>"
                f"{inventory_insight.recommendation}"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.write("")
            i1, i2, i3 = st.columns(3)
            i1.metric("Current Stock", stock_display)
            i2.metric(
                f"Demand + {safety_stock_days}d Buffer",
                f"{inventory_insight.required_stock_with_buffer:,.0f} units",
            )
            i3.metric(
                "Suggested Order Qty (Advisory)",
                f"{inventory_insight.suggested_order_qty:,.0f} units"
                if inventory_insight.suggested_order_qty is not None
                else "N/A",
            )

        with inv_col2:
            if inventory_insight.current_stock is not None:
                comp_df = pd.DataFrame(
                    {
                        "Metric": [
                            "Current Stock on Hand",
                            f"{horizon_days}-Day Forecast Demand",
                            f"Demand + {safety_stock_days}d Safety Buffer",
                        ],
                        "Units": [
                            inventory_insight.current_stock,
                            inventory_insight.forecast_total_demand,
                            inventory_insight.required_stock_with_buffer,
                        ],
                    }
                )
                fig_inv = px.bar(
                    comp_df,
                    x="Metric",
                    y="Units",
                    text="Units",
                    color="Metric",
                    color_discrete_sequence=["#1a73e8", "#e37400", "#d93025"],
                    title="Stock on Hand vs. Forecasted Requirement",
                )
                fig_inv.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
                fig_inv.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
                st.plotly_chart(fig_inv, width="stretch")

        st.caption(
            "**Data Quality Note:** Forecast accuracy and uncertainty bands depend directly on the "
            "length, continuity, and quality of the available historical sales data (90+ days recommended; "
            "1+ year needed to capture annual seasonality)."
        )

        # AI-Based Recommendations (Model Suggestions vs User Decisions)
        st.divider()
        st.subheader("AI-Based Stock Planning Recommendations (Model Suggestions vs. User Decisions)")
        st.caption(
            "Model-generated suggestions below synthesize forecast demand, holdout uncertainty, trend/seasonality, "
            "and current stock. Review each reason and record your own decision separately."
        )
        for rec in recommendations:
            decision_state = st.session_state["rec_decisions"].get(rec.rec_id, "Pending User Review")
            r_col1, r_col2 = st.columns([2.2, 1.0])
            with r_col1:
                st.markdown(
                    f"**[{rec.priority} Priority | {rec.category}]** *(Model Suggestion)*: {rec.suggestion}\n\n"
                    f"- **Reason:** {rec.reason}"
                )
            with r_col2:
                chosen = st.selectbox(
                    "User Decision",
                    options=["Pending User Review", "Accepted by User", "Dismissed by User"],
                    index=["Pending User Review", "Accepted by User", "Dismissed by User"].index(decision_state),
                    key=f"dec_{rec.rec_id}",
                )
                st.session_state["rec_decisions"][rec.rec_id] = chosen
            st.markdown("---")

        # Portfolio Watchlist + Automated Reordering Workflow
        st.subheader(f"Step 10: Inventory Risk Watchlist — {store_display_name}")
        portfolio_df = cached_portfolio_inventory(
            cleaned_df=scoped_df,
            horizon_days=horizon_days,
            model_name=selected_model,
            lead_time_days=int(lead_time_days),
            safety_stock_days=int(safety_stock_days),
            future_external_df=ext_df,
        )
        if not portfolio_df.empty:
            st.dataframe(portfolio_df, width="stretch", hide_index=True)

        st.subheader("Automated Reordering Workflow (Review & Confirmation Required)")
        if order_config.is_configured:
            st.success(f"**Ordering Integration Active:** `{order_config.masked_endpoint}`")
        else:
            st.info(
                "**Simulated Mode Active:** No `RETAIL_ORDER_API_URL` environment variable is configured. "
                "Approved orders are recorded locally in a simulated audit log instead of calling a live supplier/ERP API."
            )

        rc1, rc2 = st.columns(2)
        with rc1:
            case_pack = st.number_input("Case Pack Rounding (Units)", min_value=1, max_value=100, value=5)
        with rc2:
            moq = st.number_input("Minimum Order Quantity (MOQ)", min_value=1, max_value=500, value=10)

        proposals_df = build_reorder_proposals(
            portfolio_df,
            case_pack_size=int(case_pack),
            min_order_qty=int(moq),
        )
        if proposals_df.empty:
            st.success("All items in the current store view have sufficient stock; no reorders proposed.")
        else:
            edited_proposals = st.data_editor(
                proposals_df,
                width="stretch",
                hide_index=True,
                disabled=[
                    "store_id",
                    "store_name",
                    "product_id",
                    "product_name",
                    "risk_status",
                    "current_stock",
                    "forecast_demand",
                    "days_of_cover",
                    "recommended_order_qty",
                ],
                key=f"reorder_editor_{selected_store}_{horizon_days}",
            )
            user_confirmed = st.checkbox(
                "I have reviewed the selected SKUs and approved quantities, and I confirm submitting this reorder.",
                value=False,
                key="confirm_reorder_checkbox",
            )
            if st.button("Approve & Submit Reorder", type="primary", disabled=not user_confirmed):
                try:
                    receipt = submit_confirmed_orders(
                        approved_orders_df=edited_proposals,
                        confirmed_by_user=user_confirmed,
                        config=order_config,
                    )
                    st.session_state["order_log"].insert(0, receipt)
                    st.success(
                        f"Order `{receipt['order_reference']}` — {receipt['status']} "
                        f"({receipt['line_count']} line(s), {receipt['total_units']:,} total units; {receipt['mode']})."
                    )
                except Exception as exc:
                    st.error(f"Order submission blocked or failed: {exc}")

        if st.session_state["order_log"]:
            with st.expander("Reorder Submission Audit Log", expanded=True):
                log_rows = [
                    {
                        "Reference": entry["order_reference"],
                        "Timestamp": entry["timestamp_utc"],
                        "Mode": entry["mode"],
                        "Status": entry["status"],
                        "Line Items": entry["line_count"],
                        "Total Units": entry["total_units"],
                    }
                    for entry in st.session_state["order_log"]
                ]
                st.dataframe(pd.DataFrame(log_rows), width="stretch", hide_index=True)

        with st.expander("Download Daily Forecast & Watchlist CSVs"):
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    label=f"Download {selected_pid} Forecast CSV",
                    data=fdf.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_store}_{selected_pid}_{horizon_days}d_forecast.csv",
                    mime="text/csv",
                )
            with d2:
                if not portfolio_df.empty:
                    st.download_button(
                        label="Download Inventory Watchlist CSV",
                        data=portfolio_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"{selected_store}_inventory_watchlist_{horizon_days}d.csv",
                        mime="text/csv",
                    )

    # ------------------------------------------------------------------
    # TAB 5: Dynamic Pricing Insights & System Status
    # ------------------------------------------------------------------
    with tab5:
        st.subheader(f"Dynamic Pricing Insights (Advisory Only) — {product_name} ({selected_pid})")
        st.warning(pricing_insight.disclaimer)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "Latest Unit Price",
            f"${pricing_insight.current_price:.2f}" if pricing_insight.current_price is not None else "N/A",
        )
        p2.metric("Distinct Price Levels Observed", pricing_insight.price_points_observed)
        p3.metric(
            "Observed Price Range",
            f"${pricing_insight.price_min:.2f} – ${pricing_insight.price_max:.2f}"
            if pricing_insight.price_min is not None and pricing_insight.price_max is not None
            else "N/A",
        )
        p4.metric(
            "Price-Volume Correlation",
            f"{pricing_insight.observed_price_demand_corr:+.3f}"
            if pricing_insight.observed_price_demand_corr is not None
            else "Inconclusive",
        )

        st.markdown(f"**Advisory Suggestion:** {pricing_insight.advisory_action}")
        st.markdown(f"**Suggested Advisory Price Range:** `{pricing_insight.suggested_price_range}`")
        st.markdown(f"**Empirical Elasticity Check:** {pricing_insight.elasticity_status}")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("**Assumptions**")
            for item in pricing_insight.assumptions:
                st.markdown(f"- {item}")
        with pc2:
            st.markdown("**Expected Trade-offs**")
            for item in pricing_insight.tradeoffs:
                st.markdown(f"- {item}")

        price_plot_df = product_df[product_df["unit_price"].notna() & (product_df["unit_price"] > 0)]
        if not price_plot_df.empty and pricing_insight.price_points_observed >= 2:
            fig_price = px.scatter(
                price_plot_df,
                x="unit_price",
                y="units_sold",
                color=price_plot_df["is_promo"].map({0: "Regular", 1: "Promo"}),
                title="Observed Historical Unit Price vs. Daily Units Sold (Not Causal Elasticity)",
                labels={"unit_price": "Unit Price ($)", "units_sold": "Units Sold", "color": "Promo Flag"},
                opacity=0.65,
            )
            fig_price.update_layout(height=320)
            st.plotly_chart(fig_price, width="stretch")

        st.divider()
        st.subheader("Feature & Integration Status Summary")
        status_matrix = [
            {
                "Capability": "CSV Upload, Cleaning & Multi-Store Forecasting",
                "Mode": "Live (Local Processing)",
                "Notes": f"{cleaning_report.num_stores} store(s), {cleaning_report.num_products} product(s) active.",
            },
            {
                "Capability": "Random Forest + Optional HistGB / XGBoost",
                "Mode": "Live (Scikit-learn)",
                "Notes": "XGBoost appears automatically if `xgboost` is installed.",
            },
            {
                "Capability": "AI-Based Recommendations",
                "Mode": "Live (Transparent Statistical Synthesis)",
                "Notes": "Reasons shown; user decisions tracked separately from model suggestions.",
            },
            {
                "Capability": "Dynamic Pricing Insights",
                "Mode": "Live (Advisory Analytics)",
                "Notes": "Strictly advisory; states assumptions, trade-offs, and elasticity caveats.",
            },
            {
                "Capability": "Real-Time Sales Integration",
                "Mode": "Configured Live Endpoint" if rt_config.is_configured else "Demo Mode / Needs External POS Service",
                "Notes": rt_config.masked_endpoint if rt_config.is_configured else "Set RETAIL_POS_API_URL (+ optional RETAIL_POS_API_KEY) for live POS sync.",
            },
            {
                "Capability": "Automated Reordering",
                "Mode": "Configured Ordering API" if order_config.is_configured else "Simulated Mode / Needs External ERP Service",
                "Notes": "Requires explicit user confirmation in all modes.",
            },
            {
                "Capability": "External-Factor Integration (Weather / Holidays / Macro)",
                "Mode": "Active (Uploaded/Endpoint Data)" if active_ext_cols else "Disabled (Missing Source / Credentials)",
                "Notes": ", ".join(active_ext_cols) if active_ext_cols else "Upload an External Factors CSV or configure RETAIL_*_API_URL env vars.",
            },
        ]
        st.dataframe(pd.DataFrame(status_matrix), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
