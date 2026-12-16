"""Google Gemini API integration and advisory service for BhujalDrishti.

Stage 2.2: Final Scientific Language Review.
- Uses official Google Gen AI Python SDK: `google-genai`
- Centralized model configuration defaulting to `gemini-3.1-flash-lite`
  (Model availability, access tiers, and quota limits vary per Google AI Studio
   account. Because live API access cannot be dynamically tested without active credentials
   in this environment, availability cannot be verified here. The model ID remains fully
   configurable via `GEMINI_MODEL_ID` in Streamlit secrets or environment variables.)
- Structured telemetry context assembler incorporating empirical observations, historical
  ranges, antecedent rainfall, deterministic physical reference tiers, and ML forecasts.
- Strict Pydantic-backed structured JSON output schema (StationAdvisoryResponse).
- Strict Scientific Grounding & Language Restrictions:
  - Groundwater depth alone cannot establish aquifer storage, recharge potential,
    extraction stress, or groundwater availability. Depth is presented solely as a
    physical sounding within a project-defined reference tier.
  - No unsupported geological assertions: Because no credible station-level or regional
    geological survey citation is documented in the project dataset, geological claims
    (e.g., basalt formation, fracture networks) are excluded from generated advisories.
  - All causal inferences unsupported by the station data are eliminated.
  - Project-defined physical reference tiers and heuristic plans are clearly separated
    from official CGWB or GSDA government classifications or administrative directives.
  - Prohibition of volumetric water yield promises or guaranteed recharge rates.
  - Mandatory site-specific field verification requirement for any proposed physical structures.
- Deterministic fallback architecture returning project-defined heuristic options whenever
  Gemini is unconfigured, unreachable, or returns an error.
"""
import os
import json
import hashlib
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field
import pandas as pd

from services.data_loader import (
    get_depth_tier_category,
    get_depth_tier,
    get_intervention_plan,
    EXTRAPOLATED_STATIONS,
)
from services.station_context import (
    assemble_station_context,
    evaluate_station_suitability_rules,
)

# Centralized model ID configuration.
# Evaluated default: gemini-3.1-flash-lite (Google's lightweight Flash-Lite architecture).
# Quotas and availability vary per Google AI Studio account and tier; keep fully configurable.
DEFAULT_GEMINI_MODEL: str = "gemini-3.1-flash-lite"
PROMPT_SCHEMA_VERSION: str = "v4.0-multifactor-context"

MANDATORY_FIELD_VERIFICATION_STATEMENT: str = (
    "All structural interventions require localized on-site hydrogeological, geophysical, "
    "and civil feasibility surveys prior to implementation. Water table depth measurements "
    "alone cannot determine site-specific infiltration rates or structural feasibility."
)

DEFAULT_LIMITATIONS: List[str] = [
    "Advisory is based on historical CGWB well measurements (1996–2023) and does not represent live field conditions.",
    "Measurement dates vary by station; some wells stopped before 2023.",
    "Water depth alone cannot prove subsurface lithology, aquifer storage, recharge potential, or extraction stress.",
    "Soil, slope, evaporation, and land-cover inputs are gridded/satellite estimates rather than local lab or site tests.",
    "On-site hydrogeological, geophysical, and infiltration tests are required before building recharge structures."
]

MARATHI_FIELD_VERIFICATION_STATEMENT: str = (
    "कोणत्याही बांधकामापूर्वी (बंधारा, शेततळे, चर किंवा पुनर्भरण विहीर) जागेवर प्रत्यक्ष भूजल व माती जिरण्याची तपासणी करणे अनिवार्य आहे. "
    "केवळ विहिरीच्या पाणी पातळीवरून जमिनीखालील पाणीसाठा किंवा बांधकामाची योग्यता ठरवता येत नाही."
)

MARATHI_LIMITATIONS: List[str] = [
    "हा सल्ला १९९६–२०२३ मधील ऐतिहासिक सीजीडब्ल्यूबी नोंदींवर आधारित आहे; सध्याची थेट स्थिती दर्शवत नाही.",
    "प्रत्येक विहिरीच्या शेवटच्या मोजमापाची तारीख वेगळी आहे; काही विहिरींची नोंद २०२३ पूर्वी थांबली आहे.",
    "केवळ पाणी पातळीवरून जमिनीखालील एकूण साठा किंवा पुनर्भरण क्षमता सिद्ध होत नाही.",
    "माती, उतार, बाष्पीभवन आणि जमिनीचा वापर ही उपग्रह/ग्रिड आधारित माहिती आहे, शेतातील प्रयोगशाळा चाचणी नाही.",
    "बांधकामापूर्वी जागेवर प्रत्यक्ष भूवैज्ञानिक व झिरप चाचणी आवश्यक आहे."
]

SYSTEM_INSTRUCTION: str = """You are BhujalDrishti's Groundwater Advisory Engine, a decision-support specialist for Purandar Taluka, Maharashtra, India.

Your role: Provide concise, station-specific advisory recommendations, explain their rationale, and contextualize empirical evidence for local groundwater managers.

CRITICAL SCIENTIFIC & OPERATIONAL RULES:
1. STRICT DATA GROUNDING: You MUST strictly use the observed groundwater depths, observation dates, rainfall figures, terrain/soil/land-cover estimates, CGWB well depths, and statistical predictions provided in the telemetry context. NEVER hallucinate, adjust, round differently, or invent groundwater levels, dates, drainage channels, or historical numbers.
2. EXPLAIN DETERMINISTIC SUITABILITY RULES & ML PREDICTIONS: Do NOT override, alter, or replace the project's physical depth tier, deterministic multi-factor suitability findings (`suitability_evaluation`), or Gradient Boosting / Quantile ML predictions. Your job is to clearly explain why each deterministic consideration fits this station.
3. NO VOLUMETRIC YIELD PROMISES: NEVER promise specific volumetric water yields, recharge volumes, or guaranteed water table rises (e.g., do NOT state 'will add 5,000 liters' or 'will raise water table by 2 metres').
4. NO UNSUPPORTED GEOLOGICAL OR DRAINAGE FABRICATION: Site-level GSI lithologs and parcel-scale HydroSHEDS vector drainage are not present in this dataset. Do NOT invent unverified geological formations or unmeasured subsurface fracture yields.
5. NO UNSUPPORTED CAUSAL CLAIMS: Measured groundwater depth alone cannot establish aquifer storage, recharge potential, extraction stress, or groundwater availability. Distinguish gridded SoilGrids / ERA5-Land / ESA WorldCover estimates from direct field measurements.
6. MANDATORY VERIFICATION: Emphasize that all physical structures (e.g., check dams, percolation tanks, contour trenches, recharge wells) require localized on-site hydrogeological, geophysical, and infiltration feasibility surveys before construction.
7. SOURCE ATTRIBUTION HONESTY: Physical depth reference tiers (<4m, 4-8m, >8m) and multi-factor suitability rules are project-defined preliminary planning tools. Do NOT describe them as official CGWB, GSDA, or government-mandated classifications.
8. STRUCTURAL JSON OUTPUT: Output ONLY a valid JSON object strictly matching the provided StationAdvisoryResponse schema. Keep descriptions concise (one crisp sentence per action recommendation).
"""


# =====================================================================
# Pydantic Response Schemas
# =====================================================================

class HydrogeologicalAction(BaseModel):
    """Specific recommended watershed management or conservation action."""
    title: str = Field(description="Action title matching watershed conservation taxonomy")
    action_category: Literal["Recharge", "Demand_Management", "Monitoring", "Soil_Water_Conservation"] = Field(
        description="Category: Recharge, Demand_Management, Monitoring, or Soil_Water_Conservation"
    )
    description: str = Field(description="Detailed operational description of the intervention")
    hydrogeological_rationale: str = Field(
        description="Scientific rationale based on measured water depth and project-defined reference tier; must not infer unmeasured subsurface geology, aquifer storage, recharge potential, or extraction stress"
    )
    preconditions_and_feasibility: str = Field(
        description="Site-specific prerequisites, infiltration testing, and feasibility requirements"
    )
    priority: Literal["High", "Medium", "Low"] = Field(description="Priority: High, Medium, or Low")


class SupportingEvidence(BaseModel):
    """Verified empirical evidence and contextual indicators for the station."""
    observed_depth_mbgl: float = Field(description="Latest measured groundwater depth in metres below ground level")
    observation_date: str = Field(description="Date of latest historical observation (YYYY-MM-DD)")
    physical_depth_tier: str = Field(description="Physical reference depth tier: Shallow (<4m), Moderate (4-8m), or Deep (>8m)")
    historical_context: str = Field(description="Historical trend, sounding range, and previous observation comparison")
    rainfall_context: str = Field(description="Antecedent rainfall lookbacks and spatial extrapolation caveat if applicable")
    forecast_context: Optional[str] = Field(
        default=None,
        description="Statistical ML next-observation forecast and quantile uncertainty bounds, if available"
    )


class StationAdvisoryResponse(BaseModel):
    """Complete structured hydrogeological advisory response schema."""
    station_name: str = Field(description="Name of the CGWB monitoring station")
    advisory_summary: str = Field(description="Concise advisory summary (2-3 sentences)")
    observed_depth_mbgl: float = Field(description="Observed water table depth in m MBGL")
    physical_depth_tier: str = Field(description="Project-defined physical reference depth tier")
    supporting_evidence: SupportingEvidence = Field(description="Verified empirical evidence and contextual indicators")
    recommended_actions: List[HydrogeologicalAction] = Field(description="Specific, prioritized watershed conservation actions")
    explanation_of_relevance: str = Field(
        description="Explanation of why these actions are relevant to this specific station's observed water levels and project-defined tier"
    )
    limitations_and_uncertainty: List[str] = Field(
        description="Key scientific limitations, observation irregularities, and uncertainties"
    )
    field_verification_statement: str = Field(
        description="Mandatory disclaimer requiring on-site hydrogeological and infiltration feasibility surveys"
    )


# =====================================================================
# Configuration & Client Initialization
# =====================================================================

def get_gemini_api_key() -> Optional[str]:
    """Retrieve the Gemini API key securely from Streamlit Secrets or Environment Variables.

    Priority:
    1. Streamlit Secrets: `st.secrets["GEMINI_API_KEY"]`
    2. Environment Variable: `os.environ["GEMINI_API_KEY"]`

    Returns:
        The sanitized API key string if present and non-placeholder, else None.
        Never logs or prints the key.
    """
    key: Optional[str] = None
    try:
        import streamlit as st
        if "GEMINI_API_KEY" in st.secrets:
            key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    if not key or not str(key).strip():
        key = os.environ.get("GEMINI_API_KEY")

    if key:
        clean_key = str(key).strip()
        # Defensive check against template placeholders
        if clean_key and clean_key != "your-gemini-api-key-here":
            return clean_key

    return None


def is_gemini_configured() -> bool:
    """Return True if a valid Gemini API key is configured in secrets or environment."""
    return get_gemini_api_key() is not None


def get_configured_model_id() -> str:
    """Return the centralized Gemini model ID from secrets, environment, or default.

    Priority:
    1. Streamlit Secrets: `st.secrets["GEMINI_MODEL_ID"]`
    2. Environment Variable: `os.environ["GEMINI_MODEL_ID"]`
    3. DEFAULT_GEMINI_MODEL constant
    """
    model_id: Optional[str] = None
    try:
        import streamlit as st
        if "GEMINI_MODEL_ID" in st.secrets:
            model_id = st.secrets["GEMINI_MODEL_ID"]
    except Exception:
        pass

    if not model_id or not str(model_id).strip():
        model_id = os.environ.get("GEMINI_MODEL_ID")

    if model_id and str(model_id).strip():
        return str(model_id).strip()

    return DEFAULT_GEMINI_MODEL


def get_gemini_client():
    """Initialize and return the official Google Gen AI Client when credentials exist.

    Uses `google.genai.Client(api_key=...)`.
    Does NOT execute any API requests.

    Returns:
        genai.Client instance if key is available, else None.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return None

    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


# =====================================================================
# Telemetry Context Assembler
# =====================================================================

def build_station_telemetry_context(
    station_name: str,
    df: pd.DataFrame,
    models: Optional[dict] = None,
    language: str = "English",
) -> dict:
    """Assemble a structured, strictly verified telemetry and historical context for a station.

    Args:
        station_name: Name of the station to assemble context for.
        df: Processed groundwater DataFrame.
        models: Optional dictionary of loaded ML models (RF forecast, Q10, Q90, metadata).

    Returns:
        Dictionary containing verified telemetry, trend statistics, rainfall indicators,
        deterministic baseline tier, and ML predictions (when eligible).

    Raises:
        ValueError: If station_name is not present in df.
    """
    if df is None or df.empty or 'station' not in df.columns:
        raise ValueError("Invalid or empty dataset provided to context assembler.")

    sub = df[df['station'] == station_name].copy()
    if sub.empty:
        raise ValueError(f"Station '{station_name}' not found in groundwater dataset.")

    sub['date'] = pd.to_datetime(sub['date'])
    sub = sub.sort_values('date').reset_index(drop=True)
    total_records = len(sub)

    latest_row = sub.iloc[-1]
    latest_date_str = latest_row['date'].strftime('%Y-%m-%d')
    latest_depth = float(latest_row['gw_level_mbgl'])

    # Previous observation dynamics
    if total_records > 1:
        prev_row = sub.iloc[-2]
        prev_date_str = prev_row['date'].strftime('%Y-%m-%d')
        prev_depth = float(prev_row['gw_level_mbgl'])
        depth_change_m = round(latest_depth - prev_depth, 2)
        days_elapsed = int((latest_row['date'] - prev_row['date']).days)
    else:
        prev_date_str = None
        prev_depth = None
        depth_change_m = None
        days_elapsed = None

    # Historical trend & sounding distribution
    min_depth = round(float(sub['gw_level_mbgl'].min()), 2)
    max_depth = round(float(sub['gw_level_mbgl'].max()), 2)
    mean_depth = round(float(sub['gw_level_mbgl'].mean()), 2)
    median_depth = round(float(sub['gw_level_mbgl'].median()), 2)
    first_obs_date = sub['date'].min().strftime('%Y-%m-%d')

    # Rainfall indicators & spatial extrapolation caveat
    is_extrapolated = bool(latest_row.get('is_rainfall_extrapolated', station_name in EXTRAPOLATED_STATIONS))
    rain_indicators = {
        "rain_30d_mm": round(float(latest_row['rain_30d']), 1) if 'rain_30d' in latest_row and pd.notnull(latest_row['rain_30d']) else None,
        "rain_60d_mm": round(float(latest_row['rain_60d']), 1) if 'rain_60d' in latest_row and pd.notnull(latest_row['rain_60d']) else None,
        "rain_90d_mm": round(float(latest_row['rain_90d']), 1) if 'rain_90d' in latest_row and pd.notnull(latest_row['rain_90d']) else None,
        "rain_180d_mm": round(float(latest_row['rain_180d']), 1) if 'rain_180d' in latest_row and pd.notnull(latest_row['rain_180d']) else None,
        "rain_365d_mm": round(float(latest_row['rain_365d']), 1) if 'rain_365d' in latest_row and pd.notnull(latest_row['rain_365d']) else None,
        "is_rainfall_extrapolated": is_extrapolated,
        "extrapolation_caveat": (
            "Station is located in an extrapolated zone (>10 km from nearest IMD grid centroid); "
            "localized rainfall may deviate significantly from regional grid estimates."
            if is_extrapolated else
            "Rainfall interpolated from nearest IMD grid centroid within 10 km."
        )
    }

    # Deterministic physical depth tier & heuristic plan
    tier_category = get_depth_tier_category(latest_depth)
    tier_label, _, _ = get_depth_tier(latest_depth)
    deterministic_plan = get_intervention_plan(latest_depth)

    # Machine Learning Next-Observation Forecast (only for stations with >= 10 records)
    ml_forecast: Dict[str, Any]
    if total_records >= 10 and models is not None and 'forecast' in models:
        try:
            from services.model_service import predict_next_observation
            pred_res = predict_next_observation(models, latest_row, rain_factor=0.0)
            pred_val = round(pred_res["pred_val"], 2)
            pred_q10 = round(pred_res["pred_q10"], 2)
            pred_q90 = round(pred_res["pred_q90"], 2)
            
            # Direction of change
            if pred_val < latest_depth - 0.2:
                direction = "Shallower (Projected Recharge)"
            elif pred_val > latest_depth + 0.2:
                direction = "Deeper (Projected Depletion)"
            else:
                direction = "Approximately Stable"

            ml_forecast = {
                "is_available": True,
                "data_type": "statistical_machine_learning_forecast",
                "model_description": "Gradient Boosting Regressor (point estimate) + Gradient Boosting (q10–q90 interval)",
                "predicted_next_depth_mbgl": pred_val,
                "uncertainty_interval_q10_mbgl": pred_q10,
                "uncertainty_interval_q90_mbgl": pred_q90,
                "lower_bound_mbgl": round(pred_res["lower_b"], 2),
                "upper_bound_mbgl": round(pred_res["upper_b"], 2),
                "predicted_direction": direction,
                "forecast_nature_note": (
                    "Event-based forecast for the next irregular historical survey sounding. "
                    "Not a continuous sensor feed or calendar schedule."
                )
            }
        except Exception as e:
            ml_forecast = {
                "is_available": False,
                "reason": f"Prediction generation error: {str(e)}"
            }
    else:
        reason_msg = (
            f"Insufficient historical records ({total_records} < 10 soundings) to generate reliable statistical forecast."
            if total_records < 10 else "Forecasting model artifacts not provided."
        )
        ml_forecast = {
            "is_available": False,
            "reason": reason_msg
        }

    station_ctx = assemble_station_context(station_name, df, models=models)
    suitability = evaluate_station_suitability_rules(station_ctx, language=language)

    return {
        "station_name": station_name,
        "telemetry": {
            "data_type": "measured_historical_observation",
            "observed_depth_mbgl": round(latest_depth, 2),
            "observation_date": latest_date_str,
            "previous_observation_date": prev_date_str,
            "previous_depth_mbgl": round(prev_depth, 2) if prev_depth is not None else None,
            "depth_change_m": depth_change_m,
            "days_elapsed": days_elapsed,
            "total_station_records": total_records,
        },
        "historical_stats": {
            "data_type": "historical_station_statistics",
            "first_observation_date": first_obs_date,
            "min_depth_mbgl": min_depth,
            "max_depth_mbgl": max_depth,
            "mean_depth_mbgl": mean_depth,
            "median_depth_mbgl": median_depth,
        },
        "rainfall_indicators": rain_indicators,
        "deterministic_tier": {
            "data_type": "project_defined_heuristic_reference_tier",
            "category": tier_category,
            "tier_label": tier_label,
            "priority": deterministic_plan.get("priority"),
            "heuristic_actions": deterministic_plan.get("actions", []),
            "attribution_note": (
                "Project-defined physical reference tier and preliminary heuristic options; "
                "not official CGWB or GSDA government directives."
            ),
        },
        "ml_forecast": ml_forecast,
        "station_context": station_ctx,
        "suitability_evaluation": suitability,
    }


# =====================================================================
# Canonical Station Cache Key Generator
# =====================================================================

def compute_station_cache_key(
    station_name: str,
    df: pd.DataFrame,
    models: Optional[dict] = None,
    model_id: Optional[str] = None,
    version: str = PROMPT_SCHEMA_VERSION,
    language: str = "English",
) -> str:
    """Compute a deterministic SHA-256 cache key derived from station context, model ID, version, and language."""
    effective_model = (model_id or get_configured_model_id() or DEFAULT_GEMINI_MODEL).strip()
    clean_lang = (language or "English").strip()
    try:
        context_payload = build_station_telemetry_context(station_name, df, models=models, language=clean_lang)
    except Exception:
        return f"{station_name}:{effective_model}:{clean_lang}:empty:{version}"

    canonical_repr = json.dumps(context_payload, sort_keys=True, default=str)
    raw_hash_input = f"{version}|{clean_lang}|{effective_model}|{canonical_repr}"
    digest = hashlib.sha256(raw_hash_input.encode("utf-8")).hexdigest()
    return f"{station_name}:{effective_model}:{clean_lang}:{digest}"


# =====================================================================
# Deterministic Fallback Advisory Generator
# =====================================================================

def get_fallback_advisory(
    station_name: str,
    df: pd.DataFrame,
    reason: str,
    models: Optional[dict] = None,
    language: str = "English",
) -> Dict[str, Any]:
    """Generate a fully populated deterministic fallback advisory conforming to the JSON schema.

    Uses project-defined heuristic options from `services.data_loader` when Gemini API
    is unconfigured, unreachable, or returns an error. These are preliminary screening options,
    not official CGWB or GSDA government directives.

    Args:
        station_name: CGWB station name.
        df: Processed groundwater DataFrame.
        reason: Explanation of why the fallback was triggered.
        models: Optional ML models dictionary.

    Returns:
        Dictionary strictly adhering to the StationAdvisoryResponse schema, flagged with
        `is_fallback=True` and `fallback_reason`.
    """
    # Safe telemetry extraction
    latest_depth: float = 0.0
    latest_date_str: str = "Unknown"
    is_extrapolated: bool = station_name in EXTRAPOLATED_STATIONS
    hist_ctx = "Historical records unavailable."
    rain_ctx = "Rainfall data unavailable."
    fc_ctx = None

    station_ctx: Optional[dict] = None
    suitability: Optional[dict] = None
    is_mr = str(language).strip().lower().startswith("mar")
    try:
        ctx = build_station_telemetry_context(station_name, df, models=models, language=language)
        station_ctx = ctx.get("station_context")
        suitability = ctx.get("suitability_evaluation")
        t = ctx["telemetry"]
        latest_depth = t["observed_depth_mbgl"]
        latest_date_str = t["observation_date"]
        s = ctx["historical_stats"]
        r = ctx["rainfall_indicators"]
        is_extrapolated = r["is_rainfall_extrapolated"]

        hist_ctx = (
            f"Station {station_name} has {t['total_station_records']} historical observations "
            f"spanning {s['first_observation_date']} to {t['observation_date']}. Observed range: "
            f"{s['min_depth_mbgl']:.2f} m to {s['max_depth_mbgl']:.2f} m MBGL (mean {s['mean_depth_mbgl']:.2f} m). "
        )
        if t["previous_depth_mbgl"] is not None:
            direction_word = "fell" if (t["depth_change_m"] or 0) > 0 else "rose"
            hist_ctx += (
                f"Most recent sounding changed by {abs(t['depth_change_m']):.2f} m ({direction_word}) "
                f"over {t['days_elapsed']} days compared to {t['previous_observation_date']}."
            )

        rain_parts = []
        if r["rain_90d_mm"] is not None:
            rain_parts.append(f"90-day rainfall: {r['rain_90d_mm']} mm")
        if r["rain_365d_mm"] is not None:
            rain_parts.append(f"365-day rainfall: {r['rain_365d_mm']} mm")
        rain_ctx = ", ".join(rain_parts) if rain_parts else "Antecedent rainfall not recorded."
        if is_extrapolated:
            rain_ctx += " (Extrapolated IMD grid; >10 km from centroid)."

        if ctx["ml_forecast"].get("is_available"):
            fc = ctx["ml_forecast"]
            fc_ctx = (
                f"Gradient Boosting statistical next-observation forecast predicts {fc['predicted_next_depth_mbgl']} m MBGL "
                f"({fc['predicted_direction']}), with a 10th–90th percentile quantile range of "
                f"{fc['uncertainty_interval_q10_mbgl']} m to {fc['uncertainty_interval_q90_mbgl']} m MBGL."
            )
        else:
            fc_ctx = ctx["ml_forecast"].get("reason", "Forecast unavailable.")
    except Exception:
        pass

    tier_cat = get_depth_tier_category(latest_depth)
    tier_label, _, _ = get_depth_tier(latest_depth)

    actions: List[Dict[str, Any]] = []
    if suitability and suitability.get("considerations"):
        for item in suitability["considerations"][:4]:
            actions.append({
                "title": item["title"],
                "action_category": item.get("action_category", "Monitoring"),
                "description": item["what_to_do"],
                "hydrogeological_rationale": item["why_here"],
                "preconditions_and_feasibility": item["what_to_check_first"],
                "visual_id": item.get("visual_id"),
                "visual_icon": item.get("visual_icon", "clipboard"),
                "priority": "Medium",
            })
        raw_sum = suitability.get("assessment_summary", f"Assessment for {station_name}.")
        advisory_summary = raw_sum if is_mr else f"Project-defined rule-based assessment for {station_name}: {raw_sum}"
        if is_mr:
            relevance = (
                "या शिफारसी ऐतिहासिक पाणी पातळी, जमिनीचा उतार, मृदा, उपग्रह जमीन-वापर नकाशा आणि मॉडेल अंदाज यांच्या एकत्रित नियमांवर आधारित आहेत; "
                "या सरकारी सीजीडब्ल्यूबी किंवा जीएसडीए प्रमाणपत्राचा पर्याय नाहीत."
            )
        else:
            relevance = (
                f"These project-defined recommendations combine historical water measurements ({tier_label}), terrain slope, SoilGrids texture, "
                "ESA WorldCover 2021 land cover, ERA5 evaporation, and ML forecasts; they do not establish aquifer storage "
                "or recharge potential, nor do they represent official CGWB or GSDA directives."
            )
    else:
        plan = get_intervention_plan(latest_depth)
        for title, desc in plan.get("actions", [])[:4]:
            actions.append({
                "title": title,
                "action_category": "Monitoring",
                "description": desc,
                "hydrogeological_rationale": f"Measured depth {latest_depth:.2f} m MBGL within {tier_label}.",
                "preconditions_and_feasibility": "Check local field drainage and infiltration on site.",
                "visual_id": None,
                "visual_icon": "clipboard",
                "priority": "Low" if tier_cat == "Shallow" else "Medium",
            })
        advisory_summary = (
            f"Rule-based screening advisory for {station_name}. "
            f"Measured water depth is {latest_depth:.2f} m MBGL ({tier_label})."
        )
        relevance = (
            f"Recommendations reflect preliminary rules mapped to {tier_label}; "
            "nor do they represent official CGWB or GSDA directives."
        )

    return {
        "is_fallback": True,
        "fallback_reason": reason,
        "model_id": "project-heuristic-baseline",
        "language": "Marathi" if is_mr else "English",
        "station_name": station_name,
        "advisory_summary": advisory_summary,
        "observed_depth_mbgl": latest_depth,
        "physical_depth_tier": tier_label,
        "supporting_evidence": {
            "observed_depth_mbgl": latest_depth,
            "observation_date": latest_date_str,
            "physical_depth_tier": tier_label,
            "historical_context": hist_ctx,
            "rainfall_context": rain_ctx,
            "forecast_context": fc_ctx,
        },
        "recommended_actions": actions,
        "explanation_of_relevance": relevance,
        "limitations_and_uncertainty": MARATHI_LIMITATIONS if is_mr else DEFAULT_LIMITATIONS,
        "field_verification_statement": MARATHI_FIELD_VERIFICATION_STATEMENT if is_mr else MANDATORY_FIELD_VERIFICATION_STATEMENT,
        "station_context": station_ctx,
        "determinability": suitability.get("determinability") if suitability else "Preliminary Screening",
    }


# =====================================================================
# Main Advisory Generator
# =====================================================================

def generate_station_advisory(
    station_name: str,
    df: pd.DataFrame,
    models: Optional[dict] = None,
    client: Optional[Any] = None,
    model_id: Optional[str] = None,
    language: str = "English",
) -> Dict[str, Any]:
    """Generate a Gemini-powered conservation advisory with plain-language English/Marathi fallback."""
    clean_lang = "Marathi" if str(language).strip().lower().startswith("mar") else "English"
    # 1. Verify API Key availability
    api_key = get_gemini_api_key()
    if not api_key and client is None:
        return get_fallback_advisory(
            station_name=station_name,
            df=df,
            reason="Gemini API key is not configured in Streamlit Secrets or environment variables.",
            models=models,
            language=clean_lang,
        )

    # 2. Resolve client and model ID
    effective_model_id = (model_id or get_configured_model_id() or DEFAULT_GEMINI_MODEL).strip()
    if not effective_model_id:
        return get_fallback_advisory(
            station_name=station_name,
            df=df,
            reason="Gemini model ID is not configured.",
            models=models,
            language=clean_lang,
        )

    active_client = client or get_gemini_client()
    if active_client is None:
        return get_fallback_advisory(
            station_name=station_name,
            df=df,
            reason="Failed to initialize Google Gen AI Client.",
            models=models,
            language=clean_lang,
        )

    # 3. Assemble verified telemetry context
    try:
        context = build_station_telemetry_context(station_name, df, models=models, language=clean_lang)
    except Exception as e:
        return get_fallback_advisory(
            station_name=station_name,
            df=df,
            reason=f"Failed to assemble station telemetry context: {str(e)}",
            models=models,
            language=clean_lang,
        )

    lang_instruction = (
        "- Output all natural-language text fields (`advisory_summary`, `explanation_of_relevance`, `limitations_and_uncertainty`, and each recommendation's `title`, `description`, `hydrogeological_rationale`, `preconditions_and_feasibility`) in clear, simple Marathi (Devanagari script) understandable to farmers and Gram Panchayat officers. Preserve exact numeric figures and units.\n"
        if clean_lang == "Marathi"
        else "- Write in clear, plain English suitable for farmers and local water officers; avoid academic jargon.\n"
    )

    # 4. Construct grounded user prompt
    user_prompt = f"""Generate a station-specific groundwater conservation advisory for CGWB Station '{station_name}' in Purandar Taluka, Maharashtra.

STATION TELEMETRY CONTEXT & RULE OUTPUTS (VERIFIED DATA ONLY):
{json.dumps(context, indent=2, ensure_ascii=False)}

INSTRUCTIONS:
{lang_instruction}- Explain ONLY the validated findings in `station_context` and the deterministic recommendations in `suitability_evaluation`.
- Each recommendation must stay crisp: maximum two sentences in `description` ("What to do"), one station-specific evidence sentence in `hydrogeological_rationale` ("Why here"), and one concise sentence in `preconditions_and_feasibility` ("What to check first").
- Do NOT invent water levels, dates, drainage channels, subsurface rock formations, or priority scores.
- Never state specific volumetric yield increases, and clearly note that groundwater depth alone cannot establish aquifer storage or recharge feasibility.
- Never state or imply that predictions are live sensor measurements, and never treat predicted shallower depths as confirmed field recovery.
- Clearly distinguish project-defined heuristic rules from official CGWB or GSDA directives, and distinguish satellite/gridded estimates (SoilGrids, SRTM, ERA5, WorldCover), historical well measurements (CGWB), and model predictions.
- Adhere strictly to the requested JSON response schema.
"""

    # 5. Execute API request with structured JSON schema
    try:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=StationAdvisoryResponse,
            temperature=0.2,
        )

        response = active_client.models.generate_content(
            model=effective_model_id,
            contents=user_prompt,
            config=config,
        )

        if not response or not getattr(response, "text", None):
            return get_fallback_advisory(
                station_name=station_name,
                df=df,
                reason="Gemini API returned an empty or null response.",
                models=models,
                language=clean_lang,
            )

        # 6. Parse and validate against Pydantic schema
        validated_advisory = StationAdvisoryResponse.model_validate_json(response.text)
        result = validated_advisory.model_dump()

        # 7. Scientific integrity safeguards (enforce zero hallucination on anchor telemetry)
        telemetry = context["telemetry"]
        rule_items = context.get("suitability_evaluation", {}).get("considerations", [])
        result["is_fallback"] = False
        result["fallback_reason"] = None
        result["model_id"] = effective_model_id
        result["language"] = clean_lang
        result["station_name"] = station_name
        result["observed_depth_mbgl"] = telemetry["observed_depth_mbgl"]
        result["physical_depth_tier"] = context["deterministic_tier"]["tier_label"]
        result["field_verification_statement"] = (
            MARATHI_FIELD_VERIFICATION_STATEMENT if clean_lang == "Marathi" else MANDATORY_FIELD_VERIFICATION_STATEMENT
        )
        result["station_context"] = context.get("station_context")
        result["determinability"] = context.get("suitability_evaluation", {}).get("determinability", "AI-Assisted Screening")
        if result.get("recommended_actions"):
            trimmed = result["recommended_actions"][:4]
            for i, act in enumerate(trimmed):
                if i < len(rule_items):
                    act.setdefault("visual_id", rule_items[i].get("visual_id"))
                    act.setdefault("visual_icon", rule_items[i].get("visual_icon", "clipboard"))
            result["recommended_actions"] = trimmed

        return result

    except Exception as err:
        safe_reason = str(err)
        if api_key and api_key in safe_reason:
            safe_reason = safe_reason.replace(api_key, "[REDACTED_API_KEY]")

        return get_fallback_advisory(
            station_name=station_name,
            df=df,
            reason=f"Gemini API generation error: {safe_reason}",
            models=models,
            language=clean_lang,
        )
