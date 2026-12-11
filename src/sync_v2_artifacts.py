"""Synchronize Drive v2 model artifacts, quantile bounds, and evaluation report."""
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def build_v2_artifacts() -> None:
    """Verify v2 Track A Gradient Boosting model, train matching quantile models, and write reports/model_evaluation.json."""
    with open("reports/v2/ml_configuration.json", "r", encoding="utf-8") as f:
        ml_cfg = json.load(f)

    gb_entry = next(e for e in ml_cfg["model_registry"] if e["model_id"] == "A_gradient_boosting")
    feature_cols_fc = gb_entry["features"]

    df_train = pd.read_csv("data/v2/purandar_experimental_train.csv")
    df_val = pd.read_csv("data/v2/purandar_experimental_validation.csv")
    df_test = pd.read_csv("data/v2/purandar_experimental_test.csv")
    df_exp = pd.read_csv("data/v2/purandar_experimental_forecast.csv")

    target_col = "target_gwl_next_quarter"
    X_train, y_train = df_train[feature_cols_fc], df_train[target_col]
    X_test, y_test = df_test[feature_cols_fc], df_test[target_col]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        gb_model = joblib.load("models/v2/A_gradient_boosting.joblib")

    preds_gb = gb_model.predict(X_test)
    gb_mae = float(mean_absolute_error(y_test, preds_gb))
    gb_rmse = float(np.sqrt(mean_squared_error(y_test, preds_gb)))
    gb_r2 = float(r2_score(y_test, preds_gb))

    # Train matching q10 and q90 quantile models on the exact 16 H09_soil_climate_compact features
    q10_model = GradientBoostingRegressor(
        loss="quantile", alpha=0.10, n_estimators=150,
        learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42
    )
    q90_model = GradientBoostingRegressor(
        loss="quantile", alpha=0.90, n_estimators=150,
        learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42
    )
    q10_model.fit(X_train, y_train)
    q90_model.fit(X_train, y_train)

    os.makedirs("models/v2", exist_ok=True)
    joblib.dump(q10_model, "models/v2/A_q10.joblib")
    joblib.dump(q90_model, "models/v2/A_q90.joblib")

    preds_q10 = q10_model.predict(X_test)
    preds_q90 = q90_model.predict(X_test)
    coverage = float(np.mean((y_test >= preds_q10) & (y_test <= preds_q90)) * 100.0)
    avg_width = float(np.mean(preds_q90 - preds_q10))

    # Read official Track A results & uncertainty calibration from v2 Drive reports
    ml_res = pd.read_csv("reports/v2/ml_test_results.csv")
    base_res = pd.read_csv("reports/v2/baseline_test_results.csv")
    unc_val = pd.read_csv("reports/v2/validation_uncertainty_calibration.csv")
    unc_test = pd.read_csv("reports/v2/uncertainty_test_coverage.csv")

    def row_metrics(df_res: pd.DataFrame, model_name: str) -> dict:
        row = df_res[(df_res["Track"] == "A") & (df_res["Model"] == model_name)].iloc[0]
        return {
            "MAE": round(float(row["MAE"]), 3),
            "RMSE": round(float(row["RMSE"]), 3),
            "R2": round(float(row["R2"]), 3),
        }

    cal_val_row = unc_val[unc_val["Track"] == "A"].iloc[0]
    cal_test_row = unc_test[unc_test["Track"] == "A"].iloc[0]

    test_h = df_test["actual_forecast_horizon_days"]
    all_h = df_exp["actual_forecast_horizon_days"]

    # Preserve existing spatial map summary if present
    existing_map = {}
    if os.path.exists("reports/model_evaluation.json"):
        with open("reports/model_evaluation.json", "r", encoding="utf-8") as f:
            existing_map = json.load(f).get("results_map", {})

    metadata = {
        "dataset_version": "v2",
        "dataset_path": "data/v2/purandar_master_dataset_v2_full.csv",
        "split_year": 2019,
        "split_date": "2019-01-01",
        "active_forecast_model": "Gradient Boosting Regressor",
        "active_forecast_model_id": "A_gradient_boosting",
        "active_forecast_model_file": "models/v2/A_gradient_boosting.joblib",
        "feature_configuration": "H09_soil_climate_compact",
        "task_description": "Next calendar-quarter groundwater depth forecasting (Track A H09_soil_climate_compact: CGWB + SoilGrids + ERA5-Land)",
        "evaluation_period": {
            "train_obs_range": [str(df_train["date"].min()), str(df_train["date"].max())],
            "val_obs_range": [str(df_val["date"].min()), str(df_val["date"].max())],
            "test_obs_range": [str(df_test["date"].min()), str(df_test["date"].max())],
            "train_sample_count": int(len(df_train)),
            "val_sample_count": int(len(df_val)),
            "test_sample_count": int(len(df_test)),
        },
        "horizon_statistics": {
            "test_population": {
                "description": f"Held-out Track A test observations (2019–2023, n={len(df_test)})",
                "mean_days": float(round(test_h.mean(), 1)),
                "median_days": float(round(test_h.median(), 1)),
                "min_days": float(round(test_h.min(), 1)),
                "max_days": float(round(test_h.max(), 1)),
            },
            "overall_population": {
                "description": f"All eligible consecutive-quarter forecast pairs (1996–2023, n={len(df_exp)})",
                "mean_days": float(round(all_h.mean(), 1)),
                "median_days": float(round(all_h.median(), 1)),
                "min_days": float(round(all_h.min(), 1)),
                "max_days": float(round(all_h.max(), 1)),
            },
        },
        "feature_cols_fc": feature_cols_fc,
        "results_map": existing_map,
        "results_fc": {
            "Baseline (Persistence: gw_now)": row_metrics(base_res, "Persistence"),
            "Baseline (Historical Mean)": row_metrics(base_res, "Historical Mean"),
            "Ridge Integrated (40 predictors)": row_metrics(base_res, "A_Ridge_Integrated"),
            "Gradient Boosting Regressor": {
                "MAE": round(gb_mae, 3),
                "RMSE": round(gb_rmse, 3),
                "R2": round(gb_r2, 3),
            },
            "XGBoost Regressor": row_metrics(ml_res, "A_xgboost"),
            "Random Forest Regressor": row_metrics(ml_res, "A_random_forest"),
        },
        "uncertainty_intervals": {
            "nominal_coverage_pct": 80.0,
            "empirical_test_coverage_pct": round(coverage, 2),
            "average_interval_width_meters": round(avg_width, 2),
            "calibration_status": "uncalibrated_undercoverage" if coverage < 75.0 else "calibrated",
            "calibrated_upper_margin_m": round(float(cal_test_row["Upper_Margin"]), 2),
            "calibrated_upper_val_coverage_pct": round(float(cal_val_row["Validation_Upper_Coverage_Pct"]), 2),
            "calibrated_upper_test_coverage_pct": round(float(cal_test_row["Test_Upper_Coverage_Pct"]), 2),
        },
        "uncertainty_80pct_coverage": round(coverage, 2),
    }

    with open("reports/model_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Verified A_gradient_boosting (MAE={gb_mae:.3f}, RMSE={gb_rmse:.3f}, R2={gb_r2:.3f}) | "
        f"q10-q90 coverage={coverage:.2f}%, width={avg_width:.2f} m | "
        f"Calibrated upper margin=+{float(cal_test_row['Upper_Margin']):.2f} m ({float(cal_test_row['Test_Upper_Coverage_Pct']):.2f}%)"
    )


if __name__ == "__main__":
    build_v2_artifacts()
