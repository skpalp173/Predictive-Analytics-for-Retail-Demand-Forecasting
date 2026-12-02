"""Step 6 & Step 7: Demand forecasting model training, validation, and prediction."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import (
    EXTERNAL_FEATURE_COLUMNS,
    build_feature_matrix,
    build_single_step_features,
)

try:
    from xgboost import XGBRegressor  # type: ignore

    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    HAS_XGBOOST = False


MODEL_RANDOM_FOREST = "Random Forest (Default)"
MODEL_HIST_GB = "Histogram Gradient Boosting (Optional)"
MODEL_XGBOOST = "XGBoost (Optional)"


def available_models() -> list[str]:
    """Return selectable forecasting models, keeping Random Forest as default."""
    models = [MODEL_RANDOM_FOREST, MODEL_HIST_GB]
    if HAS_XGBOOST:
        models.append(MODEL_XGBOOST)
    return models


@dataclass
class ForecastMetrics:
    mae: float
    rmse: float
    smape_pct: float
    r2: float
    train_samples: int
    test_samples: int


@dataclass
class ForecastResult:
    product_id: str
    product_name: str
    store_id: str
    model_name: str
    horizon_days: int
    metrics: ForecastMetrics
    backtest_df: pd.DataFrame
    forecast_df: pd.DataFrame
    feature_importance: pd.DataFrame
    warnings: list[str]
    active_external_features: list[str]


def _create_regressor(model_name: str, random_state: int = 42):
    if model_name == MODEL_HIST_GB:
        return HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=10,
            random_state=random_state,
        )
    if model_name == MODEL_XGBOOST:
        if not HAS_XGBOOST or XGBRegressor is None:
            raise ImportError("xgboost is not installed in this environment.")
        return XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=-1,
        )
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )


def _compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    valid = denom > 0
    if not np.any(valid):
        return 0.0
    return float(np.mean(200.0 * np.abs(y_true[valid] - y_pred[valid]) / denom[valid]))


def _extract_feature_importance(model, feature_cols: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    else:
        importances = np.zeros(len(feature_cols), dtype=float)
    fi = pd.DataFrame({"feature": feature_cols, "importance": importances})
    return fi.sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_forecast_product(
    product_df: pd.DataFrame,
    horizon_days: int = 30,
    model_name: str = MODEL_RANDOM_FOREST,
    random_state: int = 42,
    future_external_df: pd.DataFrame | None = None,
) -> ForecastResult:
    """Train a product-level (or store-product-level) forecasting model and predict future demand."""
    df = product_df.sort_values("date").reset_index(drop=True)
    product_id = str(df["product_id"].iloc[0])
    product_name = str(df["product_name"].iloc[0])
    store_id = str(df["store_id"].iloc[0]) if "store_id" in df.columns else "STORE-DEFAULT"
    warnings: list[str] = []

    if len(df) < 45:
        warnings.append(
            f"Limited history ({len(df)} days). Forecast accuracy improves noticeably with 90+ days of historical data."
        )
    elif len(df) < 90:
        warnings.append(
            f"Moderate history ({len(df)} days). Annual seasonality patterns cannot be fully learned from under 1 year of data."
        )

    if model_name == MODEL_RANDOM_FOREST:
        warnings.append(
            "Tree-based models like Random Forest rely on observed ranges and do not extrapolate unbounded linear growth beyond historical highs."
        )

    model_df, feature_cols = build_feature_matrix(df)
    if len(model_df) < 12:
        raise ValueError(
            f"Product {product_id} has too few usable rows ({len(model_df)}) after feature creation."
        )

    test_size = min(30, max(5, int(len(model_df) * 0.2)))
    if len(model_df) - test_size < 7:
        test_size = max(2, len(model_df) // 4)

    train_df = model_df.iloc[:-test_size].copy()
    test_df = model_df.iloc[-test_size:].copy()

    X_train = train_df[feature_cols]
    y_train = train_df["units_sold"].to_numpy(dtype=float)
    X_test = test_df[feature_cols]
    y_test = test_df["units_sold"].to_numpy(dtype=float)

    eval_model = _create_regressor(model_name, random_state=random_state)
    eval_model.fit(X_train, y_train)
    y_pred_test = np.clip(eval_model.predict(X_test), 0.0, None)

    mae = float(mean_absolute_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
    smape_pct = _compute_smape(y_test, y_pred_test)
    r2 = float(r2_score(y_test, y_pred_test)) if len(y_test) >= 2 and np.var(y_test) > 0 else 0.0

    backtest_df = pd.DataFrame(
        {
            "date": test_df["date"].to_numpy(),
            "actual_units": y_test,
            "predicted_units": y_pred_test,
        }
    )

    # Refit on full feature matrix before generating forward forecast
    full_X = model_df[feature_cols]
    full_y = model_df["units_sold"].to_numpy(dtype=float)
    final_model = _create_regressor(model_name, random_state=random_state)
    final_model.fit(full_X, full_y)

    feature_importance = _extract_feature_importance(final_model, feature_cols)
    if feature_importance["importance"].sum() == 0:
        # Compute lightweight correlation proxy when a model has no built-in importances
        corrs = [
            abs(float(np.corrcoef(full_X[col], full_y)[0, 1]))
            if np.std(full_X[col]) > 0 and np.std(full_y) > 0
            else 0.0
            for col in feature_cols
        ]
        total_corr = sum(corrs) or 1.0
        feature_importance = (
            pd.DataFrame({"feature": feature_cols, "importance": [c / total_corr for c in corrs]})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # Recursive multi-step forecast
    start_date = df["date"].min()
    last_date = df["date"].max()
    history_values = df["units_sold"].astype(float).tolist()
    valid_prices = df["unit_price"].dropna()
    default_price = float(valid_prices.iloc[-1]) if not valid_prices.empty else 0.0

    active_ext = [c for c in EXTERNAL_FEATURE_COLUMNS if c in feature_cols]
    last_ext_values = {}
    for ext_col in active_ext:
        if ext_col == "is_holiday":
            last_ext_values[ext_col] = 0.0
        else:
            valid_ext = df[ext_col].dropna()
            last_ext_values[ext_col] = float(valid_ext.iloc[-1]) if not valid_ext.empty else 0.0

    future_ext_lookup: dict[pd.Timestamp, dict[str, float]] = {}
    if future_external_df is not None and not future_external_df.empty and active_ext:
        ext_sub = future_external_df.copy()
        if "store_id" in ext_sub.columns and store_id not in ("ALL_STORES", "STORE-DEFAULT"):
            store_matches = ext_sub[ext_sub["store_id"].astype(str) == store_id]
            if not store_matches.empty:
                ext_sub = store_matches
        for dt_val, grp in ext_sub.groupby("date"):
            dt_key = pd.Timestamp(dt_val).normalize()
            future_ext_lookup[dt_key] = {
                col: float(grp[col].mean())
                for col in active_ext
                if col in grp.columns and grp[col].notna().any()
            }

    if active_ext and not future_ext_lookup:
        warnings.append(
            f"External factors ({', '.join(active_ext)}) are active in training; for future dates "
            "without scheduled factor rows, recent values are carried forward (is_holiday=0)."
        )

    future_rows: list[dict[str, object]] = []
    for step in range(1, horizon_days + 1):
        target_date = last_date + pd.Timedelta(days=step)
        dt_key = pd.Timestamp(target_date).normalize()
        step_ext = dict(last_ext_values)
        if dt_key in future_ext_lookup:
            step_ext.update(future_ext_lookup[dt_key])

        X_step = build_single_step_features(
            history_values=history_values,
            target_date=target_date,
            start_date=start_date,
            feature_cols=feature_cols,
            default_price=default_price,
            external_values=step_ext,
        )
        point_pred = float(max(0.0, final_model.predict(X_step)[0]))

        # Approximate 80% prediction interval using tree spread + holdout RMSE scaling
        horizon_scale = 1.0 + 0.012 * step
        if hasattr(final_model, "estimators_"):
            X_step_arr = X_step.to_numpy()
            tree_preds = np.array(
                [est.predict(X_step_arr)[0] for est in final_model.estimators_],
                dtype=float,
            )
            spread = float(np.std(tree_preds))
            half_width = 1.28 * max(spread, rmse * 0.65) * horizon_scale
        else:
            half_width = 1.28 * max(rmse, 1.0) * horizon_scale

        lower_bound = max(0.0, point_pred - half_width)
        upper_bound = max(point_pred, point_pred + half_width)

        future_rows.append(
            {
                "date": target_date,
                "predicted_units": round(point_pred, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
            }
        )
        history_values.append(point_pred)

    forecast_df = pd.DataFrame(future_rows)
    metrics = ForecastMetrics(
        mae=round(mae, 2),
        rmse=round(rmse, 2),
        smape_pct=round(smape_pct, 1),
        r2=round(r2, 3),
        train_samples=len(train_df),
        test_samples=len(test_df),
    )

    return ForecastResult(
        product_id=product_id,
        product_name=product_name,
        store_id=store_id,
        model_name=model_name,
        horizon_days=horizon_days,
        metrics=metrics,
        backtest_df=backtest_df,
        forecast_df=forecast_df,
        feature_importance=feature_importance,
        warnings=warnings,
        active_external_features=active_ext,
    )


def compare_product_across_stores(
    cleaned_df: pd.DataFrame,
    product_id: str,
    horizon_days: int = 30,
    model_name: str = MODEL_RANDOM_FOREST,
    future_external_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast a product across every store and return summary + daily comparison."""
    sub = cleaned_df[cleaned_df["product_id"] == product_id].copy()
    summary_rows: list[dict[str, object]] = []
    daily_frames: list[pd.DataFrame] = []

    for sid, grp in sub.groupby("store_id", sort=True):
        store_name = str(grp["store_name"].iloc[0]) if "store_name" in grp.columns else str(sid)
        try:
            res = train_and_forecast_product(
                grp,
                horizon_days=horizon_days,
                model_name=model_name,
                future_external_df=future_external_df,
            )
        except ValueError:
            continue

        valid_stock = grp["current_stock"].dropna()
        stock_val = float(valid_stock.iloc[-1]) if not valid_stock.empty else np.nan
        total_fc = float(res.forecast_df["predicted_units"].sum())
        avg_hist = float(grp["units_sold"].mean())
        summary_rows.append(
            {
                "store_id": sid,
                "store_name": store_name,
                "hist_avg_daily": round(avg_hist, 2),
                "forecast_total_demand": round(total_fc, 1),
                "forecast_avg_daily": round(total_fc / max(1, horizon_days), 2),
                "current_stock": round(stock_val, 0) if not np.isnan(stock_val) else np.nan,
                "projected_gap": round(stock_val - total_fc, 1) if not np.isnan(stock_val) else np.nan,
                "test_mae": res.metrics.mae,
                "test_smape_pct": res.metrics.smape_pct,
            }
        )
        fc_copy = res.forecast_df[["date", "predicted_units"]].copy()
        fc_copy["store_id"] = sid
        fc_copy["store_name"] = store_name
        daily_frames.append(fc_copy)

    summary_df = pd.DataFrame(summary_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    return summary_df, daily_df
