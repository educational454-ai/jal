"""Multi-factor station context and evidence-based suitability layer for BhujalDrishti.

Combines historical groundwater trajectories, seasonal swings, IMD rainfall +
extrapolation flags, ISRIC SoilGrids (250 m), ERA5-Land potential evaporation,
SRTM/DEM terrain metrics, verified ESA WorldCover 2021 (10 m / 110 m) land cover,
official India-WRIS CGWB well metadata, ML next-observation forecasts, and
observation recency. Never fabricates missing environmental variables.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services.data_loader import EXTRAPOLATED_STATIONS, get_depth_tier, get_depth_tier_category

STATIC_PROFILES_PATH = Path("data/v2/purandar_station_static_profiles.csv")
GEOSPATIAL_CONTEXT_PATH = Path("data/v2/station_geospatial_context.json")
MIN_FORECAST_HISTORY = 10


def _load_static_profiles() -> pd.DataFrame:
    if STATIC_PROFILES_PATH.exists():
        return pd.read_csv(STATIC_PROFILES_PATH)
    return pd.DataFrame()


def _load_geospatial_context() -> dict[str, Any]:
    if GEOSPATIAL_CONTEXT_PATH.exists():
        with GEOSPATIAL_CONTEXT_PATH.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"sources": {}, "stations": {}}


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or pd.isna(val):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _compute_long_term_trend(sub: pd.DataFrame) -> dict[str, Any]:
    """Estimate OLS linear depth trend (m/decade) only when >= 8 observations span >= 3 years."""
    clean = sub.dropna(subset=["date", "gw_level_mbgl"]).sort_values("date")
    if len(clean) < 8:
        return {"available": False, "reason": f"Only {len(clean)} soundings (<8 required)"}
    span_years = (clean["date"].max() - clean["date"].min()).days / 365.25
    if span_years < 3.0:
        return {"available": False, "reason": f"Span {span_years:.1f} yr (<3 yr required)"}

    t_years = (clean["date"] - clean["date"].min()).dt.days.to_numpy(dtype=float) / 365.25
    y = clean["gw_level_mbgl"].to_numpy(dtype=float)
    slope_per_yr = float(np.polyfit(t_years, y, 1)[0])
    slope_per_decade = round(slope_per_yr * 10.0, 2)
    if slope_per_decade > 0.35:
        direction = "Deepening long-term tendency"
    elif slope_per_decade < -0.35:
        direction = "Shoaling (rising) long-term tendency"
    else:
        direction = "Broadly stationary long-term tendency"
    return {
        "available": True,
        "slope_m_per_decade": slope_per_decade,
        "span_years": round(span_years, 1),
        "direction": direction,
    }


def _compute_seasonal_swing(sub: pd.DataFrame) -> dict[str, Any]:
    """Compute matched May (pre-monsoon) vs November (post-monsoon) seasonal recovery if available."""
    work = sub.dropna(subset=["date", "gw_level_mbgl"]).copy()
    work["year"] = work["date"].dt.year
    work["month"] = work["date"].dt.month
    may = work[work["month"] == 5].groupby("year")["gw_level_mbgl"].mean()
    nov = work[work["month"] == 11].groupby("year")["gw_level_mbgl"].mean()
    matched = may.index.intersection(nov.index)
    if len(matched) == 0:
        return {"available": False, "matched_years": 0}
    recovery = (may.loc[matched] - nov.loc[matched]).dropna()
    return {
        "available": True,
        "matched_years": int(len(recovery)),
        "mean_recovery_m": round(float(recovery.mean()), 2),
        "mean_may_mbgl": round(float(may.loc[matched].mean()), 2),
        "mean_nov_mbgl": round(float(nov.loc[matched].mean()), 2),
    }


def assemble_station_context(
    station_name: str,
    df: pd.DataFrame,
    models: dict | None = None,
) -> dict[str, Any]:
    """Assemble multi-factor verified hydrological, soil, terrain, land-cover, and forecast context."""
    if df is None or df.empty or "station" not in df.columns:
        raise ValueError("Invalid or empty dataset provided.")

    sub = df[df["station"] == station_name].copy()
    if sub.empty:
        raise ValueError(f"Station '{station_name}' not found in dataset.")

    sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
    sub = sub.sort_values("date").reset_index(drop=True)
    n_obs = int(len(sub))
    latest = sub.iloc[-1]

    obs_date = latest["date"]
    obs_date_str = obs_date.strftime("%Y-%m-%d") if pd.notna(obs_date) else "Unknown"
    obs_year = int(obs_date.year) if pd.notna(obs_date) else None
    obs_depth = _safe_float(latest.get("gw_level_mbgl"))

    if n_obs > 1 and pd.notna(sub.iloc[-2]["date"]):
        prev_row = sub.iloc[-2]
        prev_date_str = prev_row["date"].strftime("%Y-%m-%d")
        prev_depth = _safe_float(prev_row.get("gw_level_mbgl"))
        depth_change_m = (
            round(obs_depth - prev_depth, 2)
            if obs_depth is not None and prev_depth is not None
            else None
        )
        days_elapsed = int((obs_date - prev_row["date"]).days)
    else:
        prev_date_str = None
        prev_depth = None
        depth_change_m = None
        days_elapsed = None

    valid_gwl = sub["gw_level_mbgl"].dropna()
    hist_min = round(float(valid_gwl.min()), 2) if not valid_gwl.empty else None
    hist_max = round(float(valid_gwl.max()), 2) if not valid_gwl.empty else None
    hist_mean = round(float(valid_gwl.mean()), 2) if not valid_gwl.empty else None
    hist_median = round(float(valid_gwl.median()), 2) if not valid_gwl.empty else None
    first_obs_date = sub["date"].min().strftime("%Y-%m-%d") if pd.notna(sub["date"].min()) else "Unknown"

    # Recency classification relative to 2023 archive endpoint
    if obs_year is None:
        recency_status = "Unknown"
        is_stale_record = True
    elif obs_year >= 2022:
        recency_status = f"Latest campaign ({obs_date_str}; historical archive)"
        is_stale_record = False
    else:
        recency_status = f"Older historical archive ({obs_year}; no post-{obs_year} records in dataset)"
        is_stale_record = True

    tier_cat = get_depth_tier_category(obs_depth)
    tier_label, _, _ = get_depth_tier(obs_depth)

    # Rainfall + ERA5-Land climate
    is_extrap = bool(latest.get("is_rainfall_extrapolated", station_name in EXTRAPOLATED_STATIONS))
    rain_30 = _safe_float(latest.get("rain_30d") or latest.get("rainfall_idw_sum_30d"))
    rain_90 = _safe_float(latest.get("rain_90d") or latest.get("rainfall_idw_sum_90d"))
    rain_365 = _safe_float(latest.get("rain_365d") or latest.get("rainfall_idw_sum_365d"))
    pe_90 = _safe_float(latest.get("potential_evaporation_mm_sum_90d"))
    pe_365 = _safe_float(latest.get("potential_evaporation_mm_sum_365d"))
    temp_90 = _safe_float(latest.get("temperature_c_mean_90d"))
    temp_365 = _safe_float(latest.get("temperature_c_mean_365d"))

    # Terrain + SoilGrids from static profile CSV (fallback to latest row columns)
    static_df = _load_static_profiles()
    static_row = (
        static_df[static_df["Station"] == station_name].iloc[0]
        if not static_df.empty and (static_df["Station"] == station_name).any()
        else latest
    )

    terrain = {
        "source": "DEM / SRTM 90m–990m gridded terrain metrics",
        "elevation_m": _safe_float(static_row.get("elevation_m")),
        "slope_deg": _safe_float(static_row.get("slope_deg")),
        "roughness_90m": _safe_float(static_row.get("roughness_90m")),
        "tpi_330m": _safe_float(static_row.get("tpi_330m")),
    }
    soil = {
        "source": "ISRIC SoilGrids v2.0 (250 m gridded estimate, not lab soil cores)",
        "clay_0_30_pct": _safe_float(static_row.get("clay_0_30cm_pct")),
        "sand_0_30_pct": _safe_float(static_row.get("sand_0_30cm_pct")),
        "silt_0_30_pct": _safe_float(static_row.get("silt_0_30cm_pct")),
        "cfvo_0_30_pct": _safe_float(static_row.get("cfvo_0_30cm_vol_pct")),
        "bdod_0_30_gcm3": _safe_float(static_row.get("bdod_0_30cm_g_cm3")),
        "clay_30_100_pct": _safe_float(static_row.get("clay_30_100cm_pct")),
        "sand_30_100_pct": _safe_float(static_row.get("sand_30_100cm_pct")),
    }

    # Verified ESA WorldCover 2021 + India-WRIS official well metadata
    geo_ctx = _load_geospatial_context()
    st_geo = geo_ctx.get("stations", {}).get(station_name, {})
    wris_meta = st_geo.get("wris_metadata") or {}

    geospatial = {
        "latitude": _safe_float(latest.get("latitude") or static_row.get("Latitude")),
        "longitude": _safe_float(latest.get("longitude") or static_row.get("Longitude")),
        "worldcover_center_10m": st_geo.get("worldcover_center_label"),
        "worldcover_dominant_110m": st_geo.get("worldcover_dominant_110m"),
        "worldcover_counts_110m": st_geo.get("worldcover_neighborhood_counts", {}),
        "worldcover_source": "ESA WorldCover 2021 v200 (10 m pixel & 110 m 3x3 neighborhood via Planetary Computer)",
        "wris_station_code": wris_meta.get("wris_station_code"),
        "wris_well_type": wris_meta.get("wris_well_type"),
        "wris_well_depth_m": _safe_float(wris_meta.get("wris_well_depth_m")),
        "wris_aquifer_type": wris_meta.get("wris_aquifer_type"),
        "drainage_network_status": "Not integrated at parcel scale (no verified HydroSHEDS vector layer stored locally; on-site drainage survey required)",
        "site_geology_status": (
            f"India-WRIS CGWB well registry classifies this well as {wris_meta.get('wris_well_type')} tapping an {wris_meta.get('wris_aquifer_type')} aquifer (regional Purandar setting: Deccan trap basalt); site-specific GSI/CGWB litholog cores are not integrated."
            if wris_meta.get("wris_aquifer_type")
            else "No verified station-level lithology/GSI borehole log in local dataset; on-site geological verification required."
        ),
    }

    # Next-observation ML forecast (strict >= 10 records rule)
    if n_obs >= MIN_FORECAST_HISTORY and models is not None and "forecast" in models:
        try:
            from services.model_service import predict_next_observation

            pred_res = predict_next_observation(models, latest, rain_factor=0.0)
            pred_val = round(float(pred_res["pred_val"]), 2)
            lower_b = round(float(pred_res["lower_b"]), 2)
            upper_b = round(float(pred_res["upper_b"]), 2)
            delta_m = round(pred_val - obs_depth, 2) if obs_depth is not None else None
            if delta_m is not None and delta_m < -0.2:
                direction = f"Shallower ({abs(delta_m):.2f} m)"
            elif delta_m is not None and delta_m > 0.2:
                direction = f"Deeper (+{delta_m:.2f} m)"
            else:
                direction = "Near-unchanged"
            ml_forecast = {
                "is_available": True,
                "predicted_next_depth_mbgl": pred_val,
                "lower_bound_mbgl": lower_b,
                "upper_bound_mbgl": upper_b,
                "interval_width_m": round(upper_b - lower_b, 2),
                "predicted_direction": direction,
                "predicted_tier": get_depth_tier_category(pred_val),
                "model_name": models.get("forecast_model_name", "Gradient Boosting Regressor"),
            }
        except Exception as exc:
            ml_forecast = {"is_available": False, "reason": str(exc)}
    else:
        reason = (
            f"Ineligible for Track A forecasting ({n_obs} observations < {MIN_FORECAST_HISTORY} required)"
            if n_obs < MIN_FORECAST_HISTORY
            else "Forecast model artifacts not loaded"
        )
        ml_forecast = {"is_available": False, "reason": reason}

    return {
        "station_name": station_name,
        "observation_recency": {
            "status": recency_status,
            "is_stale_archive": is_stale_record,
            "latest_year": obs_year,
        },
        "telemetry": {
            "observed_depth_mbgl": round(obs_depth, 2) if obs_depth is not None else None,
            "observation_date": obs_date_str,
            "previous_observation_date": prev_date_str,
            "previous_depth_mbgl": round(prev_depth, 2) if prev_depth is not None else None,
            "depth_change_m": depth_change_m,
            "days_elapsed": days_elapsed,
            "total_station_records": n_obs,
        },
        "deterministic_tier": {
            "category": tier_cat,
            "tier_label": tier_label,
        },
        "historical_stats": {
            "first_observation_date": first_obs_date,
            "min_depth_mbgl": hist_min,
            "max_depth_mbgl": hist_max,
            "mean_depth_mbgl": hist_mean,
            "median_depth_mbgl": hist_median,
            "trend": _compute_long_term_trend(sub),
            "seasonal_swing": _compute_seasonal_swing(sub),
        },
        "climate_and_rainfall": {
            "rain_30d_mm": round(rain_30, 1) if rain_30 is not None else None,
            "rain_90d_mm": round(rain_90, 1) if rain_90 is not None else None,
            "rain_365d_mm": round(rain_365, 1) if rain_365 is not None else None,
            "is_rainfall_extrapolated": is_extrap,
            "rainfall_source": (
                "IMD 0.25° gridded rainfall (spatially extrapolated; station outside grid bounds)"
                if is_extrap
                else "IMD 0.25° gridded rainfall (IDW interpolated inside grid bounds)"
            ),
            "pe_90d_mm": round(pe_90, 1) if pe_90 is not None else None,
            "pe_365d_mm": round(pe_365, 1) if pe_365 is not None else None,
            "temp_90d_c": round(temp_90, 1) if temp_90 is not None else None,
            "temp_365d_c": round(temp_365, 1) if temp_365 is not None else None,
        },
        "terrain": terrain,
        "soil": soil,
        "geospatial": geospatial,
        "ml_forecast": ml_forecast,
    }


_LC_MARATHI = {
    "Cropland": "शेतजमीन",
    "Grassland": "गवताळ क्षेत्र",
    "Shrubland": "झुडपांचे क्षेत्र",
    "Tree cover": "वृक्षाच्छादित क्षेत्र",
    "Built-up": "बांधकाम क्षेत्र",
    "Bare / sparse vegetation": "विरल वनस्पती / मोकळी जमीन",
}


def _lc_mr(lbl: str) -> str:
    return _LC_MARATHI.get(lbl, lbl)


def _rec_item(
    *,
    title: str,
    what_to_do: str,
    why_here: str,
    what_to_check_first: str,
    action_category: str,
    visual_id: str | None = None,
    visual_icon: str = "clipboard",
) -> dict[str, Any]:
    """Return a clean bilingual-ready recommendation card with backward-compatible keys."""
    return {
        "title": title,
        "what_to_do": what_to_do,
        "why_here": why_here,
        "what_to_check_first": what_to_check_first,
        "recommendation": what_to_do,
        "evidence": why_here,
        "required_assessment": what_to_check_first,
        "action_category": action_category,
        "visual_id": visual_id,
        "visual_icon": visual_icon,
    }


def evaluate_station_suitability_rules(
    context: dict[str, Any],
    language: str = "English",
) -> dict[str, Any]:
    """Derive 2 to 4 plain-language, station-specific conservation recommendations in English or Marathi."""
    is_mr = str(language).strip().lower().startswith("mar")
    st_name = context["station_name"]
    t = context["telemetry"]
    rec = context["observation_recency"]
    obs_depth = t.get("observed_depth_mbgl")
    obs_date = t.get("observation_date", "Unknown")
    n_obs = t.get("total_station_records", 0)
    hist = context["historical_stats"]
    clim = context["climate_and_rainfall"]
    terr = context["terrain"]
    soil = context["soil"]
    geo = context["geospatial"]
    fc = context["ml_forecast"]

    # Case 0: Unrecorded or missing critical depth -> explicit indeterminacy
    if obs_depth is None:
        item = _rec_item(
            title="सध्याच्या विहिरीची पाणी पातळी तपासा" if is_mr else "Check current well water depth",
            what_to_do=(
                "कोणत्याही संवर्धन उपायांची निवड करण्यापूर्वी विहिरीतील सद्य पाणी पातळी मोजा आणि विहिरीची स्थिती तपासा."
                if is_mr
                else "Measure the current water depth and check well condition before choosing any conservation works."
            ),
            why_here=(
                f"{st_name} स्थानकाच्या {n_obs} ऐतिहासिक नोंदींपैकी शेवटची पाणी पातळी उपलब्ध नाही."
                if is_mr
                else f"Station {st_name} has {n_obs} historical measurements, but the latest depth value is missing."
            ),
            what_to_check_first=(
                "टेप किंवा साउंडरने विहिरीतील प्रत्यक्ष मोजमाप घ्या."
                if is_mr
                else "Take a direct manual water-level measurement at the well."
            ),
            action_category="Monitoring",
            visual_icon="activity",
        )
        return {
            "determinability": "अपुरी माहिती" if is_mr else "Insufficient Evidence",
            "assessment_summary": (
                f"{st_name} साठी अलीकडील पाणी पातळी उपलब्ध नसल्याने योग्य उपाय ठरवता येत नाहीत."
                if is_mr
                else f"Suitability cannot be determined for {st_name} because the latest water depth measurement is missing."
            ),
            "considerations": [item],
        }

    slope_deg = terr.get("slope_deg")
    elev_m = terr.get("elevation_m")
    tpi_330 = terr.get("tpi_330m")
    clay_pct = soil.get("clay_0_30_pct")
    sand_pct = soil.get("sand_0_30_pct")
    cfvo_pct = soil.get("cfvo_0_30_pct")
    dom_lc = geo.get("worldcover_dominant_110m") or "Unverified land cover"
    center_lc = geo.get("worldcover_center_10m") or "Unknown"
    well_depth = geo.get("wris_well_depth_m")
    well_code = geo.get("wris_station_code")
    rain_365 = clim.get("rain_365d_mm")
    rain_90 = clim.get("rain_90d_mm")
    pe_365 = clim.get("pe_365d_mm")
    seasonal = hist.get("seasonal_swing", {})
    trend = hist.get("trend", {})

    # Case 1: Severely stale historical record (<= 2010)
    latest_yr = rec.get("latest_year")
    if rec.get("is_stale_archive") and latest_yr is not None and latest_yr <= 2010:
        yr_str = obs_year_str(obs_date)
        determinability = "केवळ जुन्या नोंदींवर आधारित" if is_mr else "Historical Screening Only"
        if is_mr:
            assessment_summary = (
                f"{st_name} येथील शेवटची मोजणी {obs_date} ची असल्यामुळे ({n_obs} नोंदी) सद्यस्थितीची अचूक शिफारस ठरवता येत नाही. "
                f"अलीकडील प्रत्यक्ष मोजमाप घेतल्यानंतरच पुढील कामे ठरवावीत."
            )
            legacy_clause = (
                f"मॉडेलचा अंदाज ({fc['predicted_next_depth_mbgl']:.2f} मी.) केवळ {yr_str} च्या नोंदीवर आधारित आहे"
                if fc.get("is_available")
                else f"{n_obs} नोंदींमुळे (<10) मॉडेल अंदाज उपलब्ध नाही"
            )
            considerations = [
                _rec_item(
                    title="जुनी निरीक्षण विहीर पुन्हा मोजा",
                    what_to_do=f"कोणतेही बांधकाम ठरवण्यापूर्वी {yr_str} मधील विहीर आज वापरात आहे का ते तपासून ताजी पाणी पातळी मोजा.",
                    why_here=f"शेवटची नोंद {obs_date} रोजी {obs_depth:.2f} मी. होती ({legacy_clause}).",
                    what_to_check_first="विहिरीची प्रत्यक्ष पाहणी करून आजची पाणी पातळी आणि उपसा तपासा.",
                    action_category="Monitoring",
                    visual_icon="activity",
                ),
                _rec_item(
                    title="नव्या मोजमापानंतर जमीन व मातीची पाहणी करा",
                    what_to_do=f"ताज्या मोजमापानंतर सभोवतालच्या {_lc_mr(dom_lc)} क्षेत्रानुसार शेतातील ओलावा टिकवण्याचे उपाय निवडा.",
                    why_here=f"उपग्रह नकाशाप्रमाणे येथे {_lc_mr(dom_lc)} आच्छादन असून जमीन उताराचा कोन {slope_deg:.1f}° आणि चिकणमाती {clay_pct:.1f}% आहे.",
                    what_to_check_first="सध्याचे पीक, मातीचा कस आणि पाण्याचा निचरा प्रत्यक्ष शेतात तपासा.",
                    action_category="Soil_Water_Conservation",
                    visual_icon="layers",
                ),
            ]
        else:
            assessment_summary = (
                f"Current suitability cannot be reliably determined for {st_name} because the latest water measurement was recorded on {obs_date} ({n_obs} measurements). "
                "Take fresh field measurements before selecting structural works."
            )
            legacy_fc_clause = (
                f"model estimate ({fc['predicted_next_depth_mbgl']:.2f} m) reflects the {yr_str} archive only, not today"
                if fc.get("is_available")
                else f"forecasting requires at least 10 records (station has {n_obs})"
            )
            considerations = [
                _rec_item(
                    title="Take fresh well-depth measurements",
                    what_to_do=f"Check whether the {yr_str} monitoring well is still active and record current depth before planning new structures.",
                    why_here=f"The last archived measurement at {st_name} was {obs_depth:.2f} m MBGL on {obs_date} ({legacy_fc_clause}).",
                    what_to_check_first="Inspect well condition and measure current water depth at the site.",
                    action_category="Monitoring",
                    visual_icon="activity",
                ),
                _rec_item(
                    title="Review farm soil care after fresh measurements",
                    what_to_do=f"Once current water depth is measured, check field moisture retention suitable for {dom_lc.lower()} land cover and a {slope_deg:.1f}° slope.",
                    why_here=f"Satellite estimates show {dom_lc.lower()} surroundings at {elev_m:.0f} m elevation with {clay_pct:.1f}% topsoil clay.",
                    what_to_check_first="Check present cropping, topsoil crusting, and local surface drainage on site.",
                    action_category="Soil_Water_Conservation",
                    visual_icon="layers",
                ),
            ]
        return {
            "determinability": determinability,
            "assessment_summary": assessment_summary,
            "considerations": considerations,
        }

    # Active stations: 2–4 plain-language, genuinely station-specific recommendations
    considerations: list[dict[str, Any]] = []

    # Factor A: Steep slope -> contour trenches vs Gentle slope + high clay -> moisture retention
    if slope_deg is not None and slope_deg >= 5.0:
        if is_mr:
            considerations.append(
                _rec_item(
                    title="उतारावर समतल चर (CCT) करून पावसाचे पाणी अडवा",
                    what_to_do="जास्त उतार असलेल्या भागात वाहणारे पावसाचे पाणी अडवण्यासाठी बांधबंदिस्ती किंवा समतल चर काढा. सपाट तळ्यांपेक्षा उतारावरील पाणी जिरवणारे उपाय येथे अधिक योग्य ठरतात.",
                    why_here=f"भू-माहितीप्रमाणे येथील जमीन {slope_deg:.1f}° उताराची असून उंच-सखल भाग ({tpi_330:.1f} मी.) व {cfvo_pct:.1f}% खडकाळ प्रमाण आहे.",
                    what_to_check_first="चर खोदण्यापूर्वी उताराची मजबुती, ओघळींची जागा आणि माती जिरण्याची क्षमता तपासा.",
                    action_category="Soil_Water_Conservation",
                    visual_id="advisory_contour_trench",
                    visual_icon="layers",
                )
            )
        else:
            considerations.append(
                _rec_item(
                    title="Slow hilltop runoff with contour trenches",
                    what_to_do="Build contour bunds or staggered trenches along the hillside to slow monsoon runoff and reduce erosion. Slope-hugging trenches suit steep terrain better than flat-floor percolation ponds.",
                    why_here=f"Satellite terrain estimates show a steep {slope_deg:.1f}° slope (TPI {tpi_330:.1f} m) with {dom_lc.lower()} cover and {cfvo_pct:.1f}% coarse fragments.",
                    what_to_check_first="Check slope stability, natural gully paths, and local soil infiltration before trench digging.",
                    action_category="Soil_Water_Conservation",
                    visual_id="advisory_contour_trench",
                    visual_icon="layers",
                )
            )
    elif slope_deg is not None and clay_pct is not None and slope_deg < 3.0 and clay_pct >= 37.0:
        if is_mr:
            considerations.append(
                _rec_item(
                    title="जमिनीतील ओलावा टिकवणे",
                    what_to_do="शेततळी किंवा जिरवण खड्ड्यांऐवजी बांधबंदिस्ती, आच्छादन (मल्चिंग) यांद्वारे मातीतील ओलावा टिकवा. चिकणमातीचे प्रमाण जास्त असल्याने पाणी हळूहळू जिरते, त्यामुळे पुनर्भरण खड्डे जपून निवडा.",
                    why_here=f"येथील जमीन {slope_deg:.2f}° मंद उताराची असून उपग्रह मृदा अंदाजानुसार ०–३० सें.मी. थरात {clay_pct:.1f}% चिकणमाती व सभोवती {_lc_mr(dom_lc)} आहे.",
                    what_to_check_first="पाणी जिरण्याचे खड्डे करण्यापूर्वी जमिनीत पाणी झिरपण्याचा दर प्रत्यक्ष तपासा.",
                    action_category="Soil_Water_Conservation",
                    visual_icon="layers",
                )
            )
        else:
            considerations.append(
                _rec_item(
                    title="Improve soil moisture retention",
                    what_to_do="Focus on farm bunding and crop mulching to keep rainwater in the root zone instead of building unscreened recharge pits. Heavy clay topsoil drains slowly, so poorly placed pits can stay waterlogged.",
                    why_here=f"Gridded estimates show a gentle {slope_deg:.2f}° slope at {elev_m:.0f} m elevation with {clay_pct:.1f}% clay topsoil and {dom_lc.lower()} surroundings.",
                    what_to_check_first="Run a simple soil infiltration test and inspect subsoil drainage before digging any recharge pit.",
                    action_category="Soil_Water_Conservation",
                    visual_icon="layers",
                )
            )

    # Factor B: Proximity to well depth OR deep depth (>8 m) -> Dug-well buffering & upstream check-dam review
    margin_to_bottom = round(well_depth - obs_depth, 2) if well_depth is not None else None
    if (
        (margin_to_bottom is not None and margin_to_bottom <= 2.5)
        or (obs_depth >= 8.0)
        or (fc.get("is_available") and fc.get("predicted_next_depth_mbgl", 0) >= 8.0)
    ):
        if is_mr:
            well_part = (
                f"अधिकृत सीजीडब्ल्यूबी नोंदीनुसार ही विहीर {well_depth:.1f} मी. खोल असून {obs_date} ची पातळी ({obs_depth:.2f} मी.) तळापासून फक्त {margin_to_bottom:.2f} मी. वर आहे."
                if (margin_to_bottom is not None and margin_to_bottom <= 4.0)
                else f"मोजलेली पातळी {obs_depth:.2f} मी. आहे; वार्षिक बाष्पीभवन अंदाज ({pe_365:.0f} मि.मी.) पावसापेक्षा ({rain_365:.0f} मि.मी.) जास्त आहे."
            )
            considerations.append(
                _rec_item(
                    title="कोरड्या महिन्यांपूर्वी विहीर साठा वाचवा व बंधारा पडताळणी करा",
                    what_to_do="उन्हाळ्यापूर्वी विहिरीचा साठा टिकवण्यासाठी पाण्याचा उपसा टप्प्याटप्प्याने नियोजित करा. तसेच नाल्यावर छोटे बंधारे शक्य आहेत का याची तांत्रिक तपासणी करा.",
                    why_here=well_part,
                    what_to_check_first="कोणताही बंधारा बांधण्यापूर्वी वरच्या पाणलोटातील प्रवाह, खडकाची सच्छिद्रता आणि ग्रामसभेची मान्यता तपासा.",
                    action_category="Recharge",
                    visual_id="advisory_check_dam",
                    visual_icon="droplet",
                )
            )
        else:
            margin_note = (
                f"Measured water ({obs_depth:.2f} m) sits just {margin_to_bottom:.2f} m above the CGWB well bottom ({well_depth:.2f} m, ID {well_code}); "
                if margin_to_bottom is not None and margin_to_bottom <= 4.0
                else (f"CGWB open well is {well_depth:.1f} m deep (ID {well_code}); " if well_depth else "")
            )
            pe_note = (
                f"estimated annual evaporation demand ({pe_365:.0f} mm) exceeds annual rainfall ({rain_365:.0f} mm)."
                if pe_365 and rain_365
                else f"latest depth reached {obs_depth:.2f} m MBGL."
            )
            considerations.append(
                _rec_item(
                    title="Protect dug-well storage before dry months",
                    what_to_do="Stagger pumping before summer and review whether small upstream check dams can slow stream flow. Avoid assuming a predicted rise guarantees full recovery until measured in the field.",
                    why_here=f"{margin_note}{pe_note}".strip(),
                    what_to_check_first="Assess rock permeability, upstream stream runoff, and local community approval before building any check dam.",
                    action_category="Recharge",
                    visual_id="advisory_check_dam",
                    visual_icon="droplet",
                )
            )

    # Factor C: Cropland dominance or large May–Nov seasonal swing -> Drip irrigation & water budgeting
    if "Cropland" in dom_lc or "Cropland" in center_lc or (seasonal.get("available") and abs(seasonal.get("mean_recovery_m", 0)) >= 2.0):
        lc_map = geo.get("worldcover_counts_110m") or {}
        if is_mr:
            swing_txt = (
                f"मे ते नोव्हेंबर दरम्यान पाणी पातळी सरासरी {seasonal['mean_recovery_m']:.2f} मी. बदलते ({seasonal['matched_years']} वर्षे)."
                if seasonal.get("available")
                else f"नोंदवलेली पातळी {hist.get('min_depth_mbgl')} ते {hist.get('max_depth_mbgl')} मी. दरम्यान राहिली आहे."
            )
            considerations.append(
                _rec_item(
                    title="ठिबक सिंचन व हंगामी पाणी बजेट वापरा",
                    what_to_do="पावसाळ्यानंतर प्रत्यक्ष विहीर पाहून रब्बी पिकांचे पाणी वेळापत्रक ठरवा आणि ठिबक किंवा तुषार सिंचनाला प्राधान्य द्या. केवळ अंदाजानुसार पाणी वाढेल असे गृहीत धरून अतिरिक्त लागवड टाळा.",
                    why_here=f"उपग्रह माहितीनुसार सभोवती {_lc_mr(dom_lc)} क्षेत्र जास्त आहे; {swing_txt}",
                    what_to_check_first="गावातील पीक नियोजन, सिंचन क्षेत्र आणि विहीर उपशाची स्थानिक नोंद तपासा.",
                    action_category="Demand_Management",
                    visual_id="advisory_drip_irrigation",
                    visual_icon="compass",
                )
            )
        else:
            lc_clean = ", ".join(f"{v}/9 {k.lower()}" for k, v in lc_map.items()) if lc_map else dom_lc.lower()
            swing_txt = (
                f"May-to-November recovery averages {seasonal['mean_recovery_m']:.2f} m over {seasonal['matched_years']} years."
                if seasonal.get("available")
                else f"recorded levels range from {hist.get('min_depth_mbgl')} to {hist.get('max_depth_mbgl')} m."
            )
            considerations.append(
                _rec_item(
                    title="Adopt drip irrigation and seasonal water budgeting",
                    what_to_do="Match rabi crop plans to actual post-monsoon water in the well rather than fixed pump hours, and expand drip or micro-sprinklers. Treat model forecasts as estimates only, not confirmed water recovery.",
                    why_here=f"ESA WorldCover 2021 shows mostly cropland around the station ({lc_clean}), and {swing_txt}",
                    what_to_check_first="Review local crop water needs and shared pumping schedules before sowing.",
                    action_category="Demand_Management",
                    visual_id="advisory_drip_irrigation",
                    visual_icon="compass",
                )
            )

    # Factor D: Extrapolated rainfall, shallow artesian peak, or wide prediction uncertainty -> Village rain & well monitoring
    if clim.get("is_rainfall_extrapolated") or (hist.get("min_depth_mbgl") is not None and hist["min_depth_mbgl"] <= 0.5) or rec.get("is_stale_archive"):
        if is_mr:
            reasons = []
            if clim.get("is_rainfall_extrapolated") and rain_365 is not None:
                reasons.append(f"येथील पाऊस नजीकच्या ग्रिडबाहेरून अंदाजलेला आहे (वार्षिक {rain_365:.0f} मि.मी.)")
            if hist.get("min_depth_mbgl") is not None and hist["min_depth_mbgl"] <= 0.5:
                reasons.append(f"मागील नोंदीत पाणी पातळी {hist['min_depth_mbgl']:.2f} मी. पर्यंत वर आली आहे")
            if fc.get("is_available") and fc.get("interval_width_m", 0) >= 5.0:
                reasons.append(f"अंदाजित पातळीची श्रेणी {fc['interval_width_m']:.2f} मी. इतकी रुंद आहे")
            considerations.append(
                _rec_item(
                    title="गावातील पर्जन्यमापन व नियमित विहीर नोंदी ठेवा",
                    what_to_do="पावसाचे अचूक चित्र मिळवण्यासाठी ग्रामपंचायत पर्जन्यमापकाच्या नोंदी विहिरीच्या हंगामी मोजमापाशी जोडा.",
                    why_here="; ".join(reasons) + "." if reasons else f"{n_obs} ऐतिहासिक नोंदींवरून नियमित तपासणी आवश्यक आहे.",
                    what_to_check_first="स्थानिक पर्जन्यमापक डेटा आणि विहिरीची मोजमाप तारीख नोंदवून ठेवा.",
                    action_category="Monitoring",
                    visual_icon="cloud_rain",
                )
            )
        else:
            mon_reasons = []
            if clim.get("is_rainfall_extrapolated"):
                mon_reasons.append(
                    f"rainfall estimates come from outside the nearest IMD grid (90d: {rain_90:.1f} mm, 365d: {rain_365:.0f} mm)"
                    if rain_90 is not None and rain_365 is not None
                    else "rainfall values are spatially extrapolated from distant grid cells"
                )
            if hist.get("min_depth_mbgl") is not None and hist["min_depth_mbgl"] <= 0.5:
                mon_reasons.append(f"past shallow peaks reached {hist['min_depth_mbgl']:.2f} m MBGL")
            if rec.get("is_stale_archive"):
                mon_reasons.append(f"measurements paused after {latest_yr}")
            if fc.get("is_available") and fc.get("interval_width_m", 0) >= 5.0:
                mon_reasons.append(f"the estimated prediction range is wide ({fc['interval_width_m']:.2f} m)")

            considerations.append(
                _rec_item(
                    title="Pair village rainfall checks with well tracking",
                    what_to_do="Record local village rain-gauge totals alongside pre- and post-monsoon well measurements to track local changes accurately.",
                    why_here="; ".join(mon_reasons).capitalize() + ".",
                    what_to_check_first="Compare local village rain logs against scheduled manual well measurements.",
                    action_category="Monitoring",
                    visual_icon="cloud_rain",
                )
            )

    considerations = considerations[:4]
    if not considerations:
        considerations.append(
            _rec_item(
                title="नियमित हंगामी मोजमाप व पाणी आढावा घ्या" if is_mr else "Track seasonal well levels and pumping",
                what_to_do=(
                    "पावसाळ्यापूर्वी व नंतर विहिरीची पाणी पातळी नोंदवा आणि गावपातळीवर पाणी वापर तपासा."
                    if is_mr
                    else "Continue measuring water depth before and after each monsoon and review village water use."
                ),
                why_here=(
                    f"{obs_date} रोजी शेवटची नोंद {obs_depth:.2f} मी. होती ({n_obs} नोंदी)."
                    if is_mr
                    else f"Latest measurement at {st_name} was {obs_depth:.2f} m MBGL on {obs_date} across {n_obs} measurements."
                ),
                what_to_check_first=(
                    "कोणत्याही बांधकामापूर्वी तज्ज्ञांकडून जागेची पाहणी करून घ्या."
                    if is_mr
                    else "Inspect the well and local hydrogeology before planning new structures."
                ),
                action_category="Monitoring",
                visual_icon="activity",
            )
        )

    elev_txt = f"{elev_m:.0f} m" if elev_m is not None else "N/A"
    slope_txt = f"{slope_deg:.2f}°" if slope_deg is not None else "N/A"
    if is_mr:
        fc_mr = (
            f"मॉडेल पुढील सर्वेक्षणात {fc['predicted_next_depth_mbgl']:.2f} मी. पातळीचा अंदाज देते (अपेक्षित श्रेणी: {fc['lower_bound_mbgl']:.2f}–{fc['upper_bound_mbgl']:.2f} मी.; हा केवळ सांख्यिकीय अंदाज आहे, प्रत्यक्ष मोजमाप नाही)."
            if fc.get("is_available")
            else "या स्थानकासाठी मॉडेल अंदाज उपलब्ध नाही."
        )
        assessment_summary = (
            f"{st_name} (उंची {elev_txt}, उतार {slope_txt}, सभोवतालचे क्षेत्र: {_lc_mr(dom_lc)}) येथे {obs_date} रोजी {obs_depth:.2f} मी. पाणी पातळी मोजली गेली. {fc_mr}"
        )
        determinability = "बहु-घटक प्राथमिक तपासणी"
    else:
        fc_txt = (
            f"Next survey prediction (approximately quarterly) estimates {fc['predicted_next_depth_mbgl']:.2f} m MBGL (estimated range: {fc['lower_bound_mbgl']:.2f}–{fc['upper_bound_mbgl']:.2f} m; estimate only, not confirmed recovery)."
            if fc.get("is_available")
            else fc.get("reason", "Forecast unavailable.")
        )
        assessment_summary = (
            f"{st_name} sits at {elev_txt} elevation ({slope_txt} slope) in {dom_lc.lower()} surroundings, with a last measured depth of {obs_depth:.2f} m MBGL on {obs_date}. {fc_txt}"
        )
        determinability = "Multi-Factor Screening"

    return {
        "determinability": determinability,
        "assessment_summary": assessment_summary,
        "considerations": considerations,
    }


def obs_year_str(obs_date: str) -> str:
    return obs_date[:4] if obs_date and len(obs_date) >= 4 else "archived"
