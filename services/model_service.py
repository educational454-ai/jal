"""Model loading and inference services for BhujalDrishti."""
import os
import sys
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning


def ensure_pickle_runtime_compat() -> None:
    """Bridge NumPy 1.x/2.x and sklearn._loss pickle module aliases across environments."""
    if "numpy._core" not in sys.modules:
        try:
            import numpy._core  # noqa: F401
        except ModuleNotFoundError:
            if hasattr(np, "core"):
                sys.modules["numpy._core"] = np.core
                if hasattr(np.core, "multiarray"):
                    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    try:
        import sklearn._loss._loss as _sk_loss  # noqa: F401
        sys.modules.setdefault("_loss", _sk_loss)
    except Exception:
        pass


@st.cache_resource
def load_models() -> dict:
    """Load machine learning models and evaluation metadata artifacts."""
    ensure_pickle_runtime_compat()
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        if os.path.exists("models/v2/A_gradient_boosting.joblib"):
            models['forecast'] = joblib.load("models/v2/A_gradient_boosting.joblib")
            models['forecast_model_name'] = "Gradient Boosting Regressor"
            models['forecast_model_id'] = "A_gradient_boosting"
        elif os.path.exists("models/gb_forecast_model.joblib"):
            models['forecast'] = joblib.load("models/gb_forecast_model.joblib")
            models['forecast_model_name'] = "Gradient Boosting Regressor"
        elif os.path.exists("models/rf_forecast_model.joblib"):
            models['forecast'] = joblib.load("models/rf_forecast_model.joblib")
            models['forecast_model_name'] = "Random Forest Regressor"

        if os.path.exists("models/v2/A_q10.joblib"):
            models['q10'] = joblib.load("models/v2/A_q10.joblib")
        elif os.path.exists("models/forecast_q10.joblib"):
            models['q10'] = joblib.load("models/forecast_q10.joblib")

        if os.path.exists("models/v2/A_q90.joblib"):
            models['q90'] = joblib.load("models/v2/A_q90.joblib")
        elif os.path.exists("models/forecast_q90.joblib"):
            models['q90'] = joblib.load("models/forecast_q90.joblib")

    if os.path.exists("reports/model_evaluation.json"):
        with open("reports/model_evaluation.json", "r", encoding="utf-8") as f:
            models['metadata'] = json.load(f)
    return models


def predict_next_observation(models: dict, latest_record: pd.Series, rain_factor: float = 0.0) -> dict:
    """Perform next-observation / next-quarter forecast inference with scenario adjustment.
    
    Args:
        models: Dictionary containing trained model objects and metadata.
        latest_record: Single row Series of the station's latest observation.
        rain_factor: Percentage adjustment (-50% to +50%) for moisture/climate scenario simulation.
            Negative values represent drier conditions (lower rainfall / higher evaporative demand);
            positive values represent wetter conditions (higher rainfall / lower evaporative demand).
        
    Returns:
        dict with projected depth, lower bound, upper bound, raw quantile predictions, and calibrated upper bound.
    """
    if 'forecast' not in models or 'q10' not in models or 'q90' not in models or 'metadata' not in models:
        raise ValueError("Forecasting models or evaluation metadata are not loaded.")
        
    meta = models['metadata']
    feature_cols = meta.get('feature_cols_fc', [])
    
    feat_dict = {}
    for col in feature_cols:
        feat_dict[col] = latest_record[col]
        
    # Apply what-if sensitivity scaling to the active model's dynamic climatic/rain predictors
    rain_mult = 1.0 + (rain_factor / 100.0)
    for rf_col in ['rain_30d', 'rain_60d', 'rain_90d', 'rain_180d', 'rain_365d']:
        if rf_col in feat_dict:
            feat_dict[rf_col] *= rain_mult

    # For v2 H09_soil_climate_compact (ERA5-Land PE features): drier (-factor) increases PE, wetter (+factor) reduces PE
    pe_mult = 1.0 - (rain_factor / 100.0)
    for pe_col in ['potential_evaporation_mm_sum_90d', 'potential_evaporation_mm_sum_365d']:
        if pe_col in feat_dict:
            feat_dict[pe_col] *= pe_mult
            
    X_input = pd.DataFrame([feat_dict])
    pred_val = float(models['forecast'].predict(X_input)[0])
    pred_q10 = float(models['q10'].predict(X_input)[0])
    pred_q90 = float(models['q90'].predict(X_input)[0])
    
    # Non-truncating physical interval bounds
    lower_b = min(pred_q10, pred_val)
    upper_b = max(pred_val, pred_q90)
    cal_margin = float(meta.get('uncertainty_intervals', {}).get('calibrated_upper_margin_m', 3.82))
    
    return {
        "pred_val": pred_val,
        "lower_b": lower_b,
        "upper_b": upper_b,
        "pred_q10": pred_q10,
        "pred_q90": pred_q90,
        "upper_calibrated": pred_val + cal_margin,
    }
