"""Unit tests for Phase 2: Screen 3 — Next-Observation Forecast and associated components."""
import json
import pytest
import pandas as pd
import numpy as np

from services.data_loader import load_data, get_status
from services.model_service import load_models, predict_next_observation
from services.metrics_service import get_model_metrics, get_uncertainty_metrics, get_horizon_stats
from components.charts import render_station_history_chart
from components.metric_cards import render_evaluation_result_cards
from components.callouts import render_forecast_methodology_expander, render_cqr_calibration_expander


@pytest.fixture(scope="module")
def dataset_and_models():
    """Load verified processed dataset and trained forecasting models."""
    df = load_data()
    models = load_models()
    return df, models


def test_active_forecast_model_is_gradient_boosting(dataset_and_models):
    """Verify that the active loaded forecasting model is Track A A_gradient_boosting."""
    from sklearn.ensemble import GradientBoostingRegressor
    _, models = dataset_and_models
    assert models.get('forecast_model_name') == 'Gradient Boosting Regressor'
    assert models.get('forecast_model_id') == 'A_gradient_boosting'
    assert isinstance(models['forecast'], GradientBoostingRegressor)
    assert models['forecast'].loss == 'squared_error'
    assert models['forecast'].n_features_in_ == 16


def test_valid_forecast_stations_selection(dataset_and_models):
    """Verify that only stations with >= 10 observations are eligible for forecasting."""
    df, _ = dataset_and_models
    valid_stations = [s for s in df['station'].unique() if (df['station'] == s).sum() >= 10]
    
    assert len(valid_stations) == 9
    assert "Saswad" in valid_stations
    assert "Jejuri" in valid_stations
    assert "Zendewadi" in valid_stations
    
    # 2 stations have < 10 records and are safely excluded from the selectbox
    all_stations = df['station'].unique()
    excluded = set(all_stations) - set(valid_stations)
    assert len(excluded) == 2
    for s in excluded:
        assert (df['station'] == s).sum() < 10


def test_baseline_prediction_mathematical_bounds(dataset_and_models):
    """Verify that baseline predictions produce valid values and ordered uncertainty bounds."""
    df, models = dataset_and_models
    valid_stations = [s for s in df['station'].unique() if (df['station'] == s).sum() >= 10]
    
    for st_name in valid_stations:
        sub = df[df['station'] == st_name].sort_values('date')
        latest_record = sub.iloc[-1]
        
        res = predict_next_observation(models, latest_record, rain_factor=0)
        
        assert 'pred_val' in res
        assert 'lower_b' in res
        assert 'upper_b' in res
        
        pred_val = float(res['pred_val'])
        lower_b = float(res['lower_b'])
        upper_b = float(res['upper_b'])
        
        assert np.isfinite(pred_val)
        assert np.isfinite(lower_b)
        assert np.isfinite(upper_b)
        
        # Inverted / ordered bounds: lower_b <= pred_val <= upper_b
        assert lower_b <= pred_val + 1e-5, f"Lower bound {lower_b} exceeds point estimate {pred_val} for {st_name}"
        assert pred_val <= upper_b + 1e-5, f"Point estimate {pred_val} exceeds upper bound {upper_b} for {st_name}"
        assert upper_b >= lower_b


def test_direction_of_change_classification(dataset_and_models):
    """Verify correct MBGL directionality: positive change means Deeper, negative means Shallower."""
    df, models = dataset_and_models
    
    # Test synthetic delta cases
    # 1. Deeper (water table fell)
    current = 4.0
    pred_deeper = 5.2
    diff = pred_deeper - current
    assert diff > 0.05
    dir_name = "Deeper (water table falls)" if diff > 0.05 else ("Shallower (water table rises)" if diff < -0.05 else "Approximately Stable")
    assert dir_name == "Deeper (water table falls)"
    
    # 2. Shallower (water table rose)
    pred_shallower = 2.8
    diff = pred_shallower - current
    assert diff < -0.05
    dir_name = "Deeper (water table falls)" if diff > 0.05 else ("Shallower (water table rises)" if diff < -0.05 else "Approximately Stable")
    assert dir_name == "Shallower (water table rises)"
    
    # 3. Approximately Stable (within 0.05 m)
    pred_stable = 4.02
    diff = pred_stable - current
    assert abs(diff) <= 0.05
    dir_name = "Deeper (water table falls)" if diff > 0.05 else ("Shallower (water table rises)" if diff < -0.05 else "Approximately Stable")
    assert dir_name == "Approximately Stable"


def test_rainfall_what_if_simulation_responsiveness(dataset_and_models):
    """Verify that hypothetical rainfall scaling generates responsive predictions."""
    df, models = dataset_and_models
    sub = df[df['station'] == 'Jejuri'].sort_values('date')
    latest_record = sub.iloc[-1]
    
    base_res = predict_next_observation(models, latest_record, rain_factor=0)
    drought_res = predict_next_observation(models, latest_record, rain_factor=-30)
    surplus_res = predict_next_observation(models, latest_record, rain_factor=30)
    
    assert base_res['pred_val'] != drought_res['pred_val'] or base_res['pred_val'] != surplus_res['pred_val']
    # Under surplus rain (+30%), Jejuri water table is shallower (lower MBGL) than under drought (-30%)
    assert surplus_res['pred_val'] < drought_res['pred_val']


def test_exact_evaluation_metrics_consistency():
    """Verify exact held-out test evaluation figures against reports/model_evaluation.json."""
    with open("reports/model_evaluation.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    m = get_model_metrics(meta)
    unc = get_uncertainty_metrics(meta)
    h = get_horizon_stats(meta)
    
    # Track A Gradient Boosting Regressor (active v2 model)
    assert m['model_name'] == 'Gradient Boosting Regressor'
    assert m['mae'] == 1.708
    assert m['rmse'] == 2.281
    assert m['r2'] == 0.465
    
    # Baseline Persistence
    assert m['pers_mae'] == 2.488
    assert m['pers_rmse'] == 3.348
    assert m['pers_r2'] == -0.153
    
    # Error Reduction (~31.4% MAE reduction)
    gb_err_reduction = ((m['pers_mae'] - m['mae']) / m['pers_mae']) * 100.0
    assert abs(gb_err_reduction - 31.35) < 0.1
    
    # Uncertainty (q10-q90 + calibrated upper margin)
    assert unc['coverage_pct'] == 59.09
    assert unc['average_width_m'] == 3.69
    assert unc['calibrated_upper_margin_m'] == 3.82
    assert unc['calibrated_upper_test_coverage_pct'] == 93.18
    
    # Horizon (v2 Track A test n=88, eligible forecast pairs n=596)
    assert h['test']['median_days'] == 92.0
    assert h['test']['mean_days'] == 86.0
    assert h['overall']['median_days'] == 91.0
    assert h['overall']['mean_days'] == 90.7


def test_forecast_screen_code_scientific_disclaimers():
    """Verify that screens/forecast.py contains necessary scientific disclaimers and avoids false claims."""
    with open("screens/forecast.py", "r", encoding="utf-8") as f:
        code = f.read()

    assert "Groundwater Forecast" in code
    assert "Estimated Prediction Range" in code
    assert "below its intended" in code.lower()
    assert "render_cqr_calibration_expander" in code
    assert "render_plotly_forecast_history" in code
    assert "render_depth_comparison_svg" in code
    assert "not a physical aquifer simulation" in code.lower()
    assert "not a present-day groundwater level" in code.lower()
    # Ensure zero emojis leak into the scientific UI code
    for bad_char in ("🔮", "💧", "📈", "📍", "⚠️", "✅"):
        assert bad_char not in code


def test_forecast_screen_clarity_improvements():
    """Verify scientific clarity invariants in the redesigned Groundwater Forecast screen."""
    with open("screens/forecast.py", "r", encoding="utf-8") as f:
        code = f.read()

    # 1. Dynamic station eligibility clarity (>= 10 historical observations)
    assert "MIN_FORECAST_OBSERVATIONS = 10" in code
    assert "n_eligible" in code and "n_total" in code

    # 2. Forecast horizon interpretation clarity
    assert "next survey prediction (approximately quarterly)" in code.lower()
    assert "median_days" in code
    assert "not a fixed survey date" in code.lower()

    # 3. Cross-page navigation preservation
    assert "Gradient Boosting" in code
    assert "_pending_map_station" in code
    assert "ds_ai_station_selector" in code


def test_sensitivity_curve_actual_model_inference():
    """Verify compute_sensitivity_curve evaluates actual model predictions across -50%..+50%."""
    from components.forecast_viz import compute_sensitivity_curve
    from services.data_loader import get_latest_per_station

    models = load_models()
    df = load_data()
    latest = get_latest_per_station(df)
    jejuri = latest[latest["station"] == "Jejuri"].iloc[0]

    curve = compute_sensitivity_curve(models, jejuri)
    assert len(curve) == 21
    assert int(curve["factor"].min()) == -50
    assert int(curve["factor"].max()) == 50

    baseline_row = curve[curve["factor"] == 0].iloc[0]
    direct_base = predict_next_observation(models, jejuri, rain_factor=0.0)
    assert abs(float(baseline_row["pred_val"]) - float(direct_base["pred_val"])) < 1e-6
    assert abs(float(baseline_row["pe_multiplier"]) - 1.0) < 1e-6


def test_grouped_feature_importances_exact_track_a():
    """Verify feature importance extraction uses the exact 16 Track A features summing to 1.0."""
    from components.forecast_viz import get_grouped_feature_importances

    models = load_models()
    est = models["forecast"]
    feat_names = list(est.feature_names_in_)
    imp_df = get_grouped_feature_importances(est, feat_names)
    assert len(imp_df) == len(feat_names) == 16
    assert abs(float(imp_df["importance"].sum()) - 1.0) < 1e-5
    expected_groups = {
        "Historical groundwater depth",
        "Seasonal indicators",
        "Soil properties",
        "Climate and evaporative demand",
    }
    assert set(imp_df["category"].unique()).issubset(expected_groups)


def test_track_a_evaluation_isolation_and_exact_metrics():
    """Verify Track A evaluation tables never mix Track B cohorts and match published metrics."""
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
    from components.forecast_viz import (
        load_track_a_evaluation_tables,
        load_track_a_test_predictions,
    )

    comp_df, val_df = load_track_a_evaluation_tables()
    assert not comp_df.empty and not val_df.empty
    assert set(comp_df["Track"].unique()) == {"A"}
    assert set(val_df["Track"].unique()) == {"A"}
    assert (comp_df["Samples"] == 88).all()
    assert (val_df["Samples"] == 85).all()

    preds_df = load_track_a_test_predictions()
    assert len(preds_df) == 88
    assert set(preds_df["Track"].unique()) == {"A"}

    mae = float(mean_absolute_error(preds_df["Actual_GWL"], preds_df["Predicted_GWL"]))
    rmse = float(root_mean_squared_error(preds_df["Actual_GWL"], preds_df["Predicted_GWL"]))
    r2 = float(r2_score(preds_df["Actual_GWL"], preds_df["Predicted_GWL"]))
    assert round(mae, 3) == 1.708
    assert round(rmse, 3) == 2.281
    assert round(r2, 3) == 0.465


def test_depth_comparison_svg_handles_negative_artesian_depth():
    """Ensure depth comparison SVG computes clean bounds even for negative artesian MBGL values."""
    from components.forecast_viz import render_depth_comparison_svg
    from unittest.mock import patch

    captured = []
    with patch("components.forecast_viz.st.markdown", side_effect=lambda s, **kw: captured.append(s)), \
         patch("components.forecast_viz.st.caption"):
        render_depth_comparison_svg(observed_mbgl=-0.4, predicted_mbgl=2.15, obs_date_str="05 Nov 2009", theme="light")

    assert len(captured) == 1
    svg_html = captured[0]
    assert "<svg" in svg_html
    assert "-0.40 m MBGL" in svg_html
    assert "2.15 m MBGL" in svg_html
    assert "Ground Surface (0.0 m)" in svg_html
    assert "shared vertical scale: -1.5 to 14.0 m" in svg_html
    # Ensure zero 4-space indented lines exist that trigger Markdown code blocks
    assert all(not line.startswith("    ") for line in svg_html.splitlines())
