"""Audited held-out Prediction Validation and Independent External Validation services."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

TRAIN_CSV = Path("data/v2/purandar_experimental_train.csv")
VAL_CSV = Path("data/v2/purandar_experimental_validation.csv")
TEST_CSV = Path("data/v2/purandar_experimental_test.csv")
GEO_CTX_PATH = Path("data/v2/station_geospatial_context.json")
EVAL_JSON_PATH = Path("reports/model_evaluation.json")

MIN_STATION_METRIC_SAMPLES = 10


@st.cache_data
def run_temporal_leakage_audit() -> dict[str, Any]:
    """Verify strict chronological split boundaries and absence of target leakage features."""
    if not (TRAIN_CSV.exists() and VAL_CSV.exists() and TEST_CSV.exists() and EVAL_JSON_PATH.exists()):
        return {"passed": False, "reason": "Missing split CSV or evaluation config files."}

    df_train = pd.read_csv(TRAIN_CSV)
    df_val = pd.read_csv(VAL_CSV)
    df_test = pd.read_csv(TEST_CSV)
    with EVAL_JSON_PATH.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    feat_cols = meta.get("feature_cols_fc", [])
    forbidden = {
        "target_gwl_next_quarter",
        "target_gwl_change_next_quarter",
        "next_observation_date",
        "actual_forecast_horizon_days",
        "gw_level_next",
        "days_to_next_obs",
    }
    leaked_features = sorted(forbidden.intersection(feat_cols))

    train_max_target = str(pd.to_datetime(df_train["next_observation_date"]).max().date())
    val_min_obs = str(pd.to_datetime(df_val["date"]).min().date())
    val_max_target = str(pd.to_datetime(df_val["next_observation_date"]).max().date())
    test_min_obs = str(pd.to_datetime(df_test["date"]).min().date())
    test_max_target = str(pd.to_datetime(df_test["next_observation_date"]).max().date())

    zero_crossings = bool(
        (not df_train["boundary_crossing"].any())
        and (not df_val["boundary_crossing"].any())
        and (not df_test["boundary_crossing"].any())
    )
    strict_order = bool(train_max_target < val_min_obs and val_max_target < test_min_obs)
    passed = bool(zero_crossings and strict_order and not leaked_features)

    return {
        "passed": passed,
        "train_n": int(len(df_train)),
        "val_n": int(len(df_val)),
        "test_n": int(len(df_test)),
        "train_window": f"{df_train['date'].min()} to {df_train['date'].max()} (targets <= {train_max_target})",
        "val_window": f"{val_min_obs} to {df_val['date'].max()} (targets <= {val_max_target})",
        "test_window": f"{test_min_obs} to {df_test['date'].max()} (targets <= {test_max_target})",
        "zero_boundary_crossings": zero_crossings,
        "leaked_features": leaked_features,
    }


@st.cache_data
def build_validation_dataset() -> pd.DataFrame:
    """Reproduce Track A held-out test predictions using frozen model artifacts with baseline comparisons."""
    if not (TEST_CSV.exists() and TRAIN_CSV.exists() and EVAL_JSON_PATH.exists()):
        return pd.DataFrame()

    df_train = pd.read_csv(TRAIN_CSV)
    df_val = pd.read_csv(VAL_CSV) if VAL_CSV.exists() else pd.DataFrame()
    df_test = pd.read_csv(TEST_CSV)
    with EVAL_JSON_PATH.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    feat_cols = meta["feature_cols_fc"]
    train_target_mean = float(df_train["target_gwl_next_quarter"].mean())

    # Leak-free pre-2019 Seasonal Baseline (station + target quarter mean using Train+Val only)
    pre2019 = pd.concat([df_train, df_val], ignore_index=True) if not df_val.empty else df_train.copy()
    pre2019["target_quarter"] = pd.to_datetime(pre2019["next_observation_date"]).dt.quarter
    sq_counts = pre2019.groupby(["Station", "target_quarter"])["target_gwl_next_quarter"].count()
    sq_means = pre2019.groupby(["Station", "target_quarter"])["target_gwl_next_quarter"].mean()
    st_means = pre2019.groupby("Station")["target_gwl_next_quarter"].mean()
    global_pre_mean = float(pre2019["target_gwl_next_quarter"].mean())

    test_target_quarters = pd.to_datetime(df_test["next_observation_date"]).dt.quarter
    seasonal_preds = np.array(
        [
            float(sq_means[(st, tq)])
            if (st, tq) in sq_means.index and int(sq_counts.get((st, tq), 0)) >= 2
            else float(st_means.get(st, global_pre_mean))
            for st, tq in zip(df_test["Station"], test_target_quarters)
        ],
        dtype=float,
    )

    geo_stations: dict[str, Any] = {}
    if GEO_CTX_PATH.exists():
        with GEO_CTX_PATH.open("r", encoding="utf-8") as fh:
            geo_stations = json.load(fh).get("stations", {})

    import joblib
    from services.model_service import ensure_pickle_runtime_compat

    ensure_pickle_runtime_compat()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        gb_model = joblib.load("models/v2/A_gradient_boosting.joblib")
        q10_model = joblib.load("models/v2/A_q10.joblib")
        q90_model = joblib.load("models/v2/A_q90.joblib")
        rf_model = (
            joblib.load("models/v2/A_random_forest.joblib")
            if Path("models/v2/A_random_forest.joblib").exists()
            else None
        )

    X_test = df_test[feat_cols]
    y_actual = df_test["target_gwl_next_quarter"].to_numpy(dtype=float)
    y_anchor = df_test["gwl_current"].to_numpy(dtype=float)
    y_pred = gb_model.predict(X_test)
    y_q10 = q10_model.predict(X_test)
    y_q90 = q90_model.predict(X_test)

    if rf_model is not None and hasattr(rf_model, "feature_names_in_"):
        y_rf = rf_model.predict(df_test[list(rf_model.feature_names_in_)])
    else:
        y_rf = np.full(len(df_test), np.nan)

    obs_delta = y_actual - y_anchor
    pred_delta = y_pred - y_anchor
    direction_matched = (
        ((obs_delta > 0) & (pred_delta > 0))
        | ((obs_delta < 0) & (pred_delta < 0))
        | ((obs_delta == 0) & (np.abs(pred_delta) < 0.05))
    )

    station_codes = [
        (geo_stations.get(st, {}).get("wris_metadata") or {}).get("wris_station_code") or f"OBS_{obs_id}"
        for st, obs_id in zip(df_test["Station"], df_test["_id"])
    ]

    val_df = pd.DataFrame(
        {
            "station_id": station_codes,
            "station_name": df_test["Station"],
            "prediction_cutoff_date": pd.to_datetime(df_test["date"]),
            "target_observation_date": pd.to_datetime(df_test["next_observation_date"]),
            "anchor_depth_mbgl": np.round(y_anchor, 4),
            "actual_observed_depth": np.round(y_actual, 4),
            "predicted_depth": np.round(y_pred, 4),
            "absolute_error": np.round(np.abs(y_actual - y_pred), 4),
            "squared_error": np.round((y_actual - y_pred) ** 2, 4),
            "signed_error": np.round(y_pred - y_actual, 4),
            "observed_change": np.round(obs_delta, 4),
            "predicted_change": np.round(pred_delta, 4),
            "direction_matched": direction_matched,
            "lower_quantile_q10": np.round(y_q10, 4),
            "upper_quantile_q90": np.round(y_q90, 4),
            "within_q10_q90": (y_actual >= y_q10) & (y_actual <= y_q90),
            "persistence_pred": np.round(y_anchor, 4),
            "seasonal_baseline_pred": np.round(seasonal_preds, 4),
            "historical_mean_pred": round(train_target_mean, 4),
            "random_forest_pred": np.round(y_rf, 4),
            "model_name": "A_gradient_boosting",
            "evaluation_split": "Held-out Test (Track A, 2019–2023)",
        }
    )
    return val_df.sort_values(["station_name", "target_observation_date"]).reset_index(drop=True)


def compute_directional_accuracy_pct(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    y_anchor: np.ndarray,
) -> float | None:
    """Compute directional change match rate (%) relative to anchor depth; None when zero change is constant."""
    if len(y_true) == 0:
        return None
    obs_d = np.asarray(y_true, dtype=float) - np.asarray(y_anchor, dtype=float)
    pred_d = np.asarray(y_hat, dtype=float) - np.asarray(y_anchor, dtype=float)
    if np.allclose(pred_d, 0.0, atol=1e-9):
        return None
    matched = (
        ((obs_d > 0) & (pred_d > 0))
        | ((obs_d < 0) & (pred_d < 0))
        | ((obs_d == 0) & (np.abs(pred_d) < 0.05))
    )
    return round(float(np.mean(matched) * 100.0), 1)


def _metric_row(
    name: str,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    y_anchor: np.ndarray | None = None,
) -> dict[str, Any]:
    dir_acc = compute_directional_accuracy_pct(y_true, y_hat, y_anchor) if y_anchor is not None else None
    r2_val: float | None = round(float(r2_score(y_true, y_hat)), 3) if np.var(y_true) > 1e-9 else None
    return {
        "Model": name,
        "Samples": int(len(y_true)),
        "MAE": round(float(mean_absolute_error(y_true, y_hat)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_hat)), 3),
        "R2": r2_val,
        "Direction Acc (%)": f"{dir_acc:.1f}%" if dir_acc is not None else "— (no change)",
    }


def compute_validation_metrics(
    sub_df: pd.DataFrame,
    min_n: int = MIN_STATION_METRIC_SAMPLES,
) -> dict[str, Any]:
    """Compute held-out metrics & baseline comparisons on identical samples when statistically meaningful."""
    n = int(len(sub_df))
    if n == 0:
        return {
            "n": 0,
            "meaningful": False,
            "reason": "No held-out observations in the 2019–2023 test split for this station.",
            "dir_acc_pct": None,
            "comparison": pd.DataFrame(),
        }

    y_true = sub_df["actual_observed_depth"].to_numpy(dtype=float)
    y_gb = sub_df["predicted_depth"].to_numpy(dtype=float)
    y_anchor = sub_df["anchor_depth_mbgl"].to_numpy(dtype=float) if "anchor_depth_mbgl" in sub_df.columns else sub_df["persistence_pred"].to_numpy(dtype=float)
    coverage_pct = round(float(sub_df["within_q10_q90"].mean() * 100.0), 2)
    mean_width = round(float((sub_df["upper_quantile_q90"] - sub_df["lower_quantile_q10"]).mean()), 2)
    gb_dir_acc = compute_directional_accuracy_pct(y_true, y_gb, y_anchor)

    if n < min_n:
        return {
            "n": n,
            "meaningful": False,
            "reason": f"Only {n} held-out observations (< {min_n} minimum for stable RMSE/R²).",
            "mae": round(float(mean_absolute_error(y_true, y_gb)), 3),
            "dir_acc_pct": gb_dir_acc,
            "coverage_pct": coverage_pct,
            "mean_width_m": mean_width,
            "comparison": pd.DataFrame(),
        }

    rows = [
        _metric_row("Gradient Boosting (Deployed)", y_true, y_gb, y_anchor),
        _metric_row("Persistence (Last Depth)", y_true, sub_df["persistence_pred"].to_numpy(dtype=float), y_anchor),
    ]
    if "seasonal_baseline_pred" in sub_df.columns:
        rows.append(
            _metric_row(
                "Seasonal Baseline (Pre-2019 Quarter)",
                y_true,
                sub_df["seasonal_baseline_pred"].to_numpy(dtype=float),
                y_anchor,
            )
        )
    rows.append(
        _metric_row("Historical Mean (Train Avg)", y_true, sub_df["historical_mean_pred"].to_numpy(dtype=float), y_anchor)
    )
    if sub_df["random_forest_pred"].notna().all():
        rows.append(
            _metric_row("Random Forest (Benchmark)", y_true, sub_df["random_forest_pred"].to_numpy(dtype=float), y_anchor)
        )

    gb_metrics = rows[0]
    return {
        "n": n,
        "meaningful": True,
        "mae": gb_metrics["MAE"],
        "rmse": gb_metrics["RMSE"],
        "r2": gb_metrics["R2"],
        "dir_acc_pct": gb_dir_acc,
        "coverage_pct": coverage_pct,
        "mean_width_m": mean_width,
        "comparison": pd.DataFrame(rows),
    }


def format_validation_download_csv(sub_df: pd.DataFrame) -> str:
    """Format held-out validation records with clean export columns matching CSV specification."""
    if sub_df is None or sub_df.empty:
        return ""
    export_df = pd.DataFrame(
        {
            "station_id": sub_df["station_id"],
            "station_name": sub_df["station_name"],
            "forecast_anchor_date": pd.to_datetime(sub_df["prediction_cutoff_date"]).dt.strftime("%Y-%m-%d"),
            "target_date": pd.to_datetime(sub_df["target_observation_date"]).dt.strftime("%Y-%m-%d"),
            "actual_depth": sub_df["actual_observed_depth"],
            "predicted_depth": sub_df["predicted_depth"],
            "absolute_error": sub_df["absolute_error"],
            "baseline_prediction": sub_df["persistence_pred"],
            "seasonal_baseline_prediction": sub_df.get("seasonal_baseline_pred", np.nan),
            "direction_matched": sub_df.get("direction_matched", pd.Series(dtype=bool)),
            "lower_quantile_q10": sub_df["lower_quantile_q10"],
            "upper_quantile_q90": sub_df["upper_quantile_q90"],
            "within_q10_q90": sub_df["within_q10_q90"],
            "evaluation_split": sub_df["evaluation_split"],
        }
    )
    return export_df.to_csv(index=False)


def build_external_validation_table(df: pd.DataFrame, models: dict) -> dict[str, Any]:
    """Assemble honest external validation status matching official India-WRIS CGWB well IDs."""
    from services.data_loader import get_latest_per_station
    from services.model_service import predict_next_observation

    geo_data: dict[str, Any] = {}
    if GEO_CTX_PATH.exists():
        with GEO_CTX_PATH.open("r", encoding="utf-8") as fh:
            geo_data = json.load(fh)

    wris_audit = geo_data.get("sources", {}).get("wris_audit", {})
    geo_stations = geo_data.get("stations", {})
    latest_all = get_latest_per_station(df).sort_values("station")
    station_counts = df.groupby("station").size()

    rows = []
    for _, row in latest_all.iterrows():
        st_name = str(row["station"])
        n_obs = int(station_counts.get(st_name, 0))
        wris = (geo_stations.get(st_name, {}).get("wris_metadata")) or {}
        wris_code = wris.get("wris_station_code") or "Unmatched (historical station)"
        obs_dt = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")

        if n_obs >= 10 and models and "forecast" in models:
            res = predict_next_observation(models, row, rain_factor=0.0)
            pred_str = f"{res['pred_val']:.2f} m"
            q_str = f"{res['lower_b']:.2f}–{res['upper_b']:.2f} m"
        else:
            pred_str = "Ineligible (<10 obs)"
            q_str = "—"

        rows.append(
            {
                "Station": st_name,
                "Official CGWB ID": wris_code,
                "Last Known Observation": obs_dt,
                "Forecasted Depth": pred_str,
                "q10–q90 Interval": q_str,
                "Actual Subsequent Date": "Unavailable post-cutoff",
                "Actual Observed Depth": "—",
                "Prediction Error": "—",
                "Inside Interval": "Pending",
                "Official Data Source": "India-WRIS / CGWB API (2023-05-11..2026-12-12)",
                "Validation Status": "External validation pending",
            }
        )

    return {
        "has_external_records": False,
        "status_label": "External validation pending",
        "status_message": "External validation pending — subsequent verified measurements unavailable.",
        "audit_summary": wris_audit.get(
            "note",
            "Official India-WRIS CGWB API checked after 2023-05-10 with 0 post-cutoff Purandar records available.",
        ),
        "table": pd.DataFrame(rows),
    }
