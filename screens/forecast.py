"""Simplified, plain-language Groundwater Forecast screen for BhujalDrishti."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.callouts import render_cqr_calibration_expander
from components.forecast_viz import (
    compute_sensitivity_curve,
    get_grouped_feature_importances,
    load_track_a_evaluation_tables,
    load_track_a_test_predictions,
    render_depth_comparison_svg,
    render_pipeline_architecture_svg,
    render_plotly_feature_importance,
    render_plotly_forecast_history,
    render_plotly_model_comparison,
    render_plotly_observed_vs_predicted,
    render_plotly_residuals,
    render_plotly_sensitivity_curve,
    render_plotly_uncertainty_interval,
    render_plotly_validation_scatter,
    render_plotly_validation_timeseries,
)
from components.icons import svg_icon
from components.sidebar import navigate_to
from services.data_loader import (
    EXTRAPOLATED_STATIONS,
    get_depth_tier,
    get_depth_tier_category,
    get_eligible_forecast_stations,
    get_latest_per_station,
)
from services.metrics_service import (
    get_horizon_stats,
    get_model_metrics,
    get_uncertainty_metrics,
)
from services.model_service import predict_next_observation
from services.validation_service import (
    build_external_validation_table,
    build_validation_dataset,
    compute_validation_metrics,
    format_validation_download_csv,
    run_temporal_leakage_audit,
)
from styles.theme import get_current_theme


MIN_FORECAST_OBSERVATIONS = 10


def _compact_html(raw: str) -> str:
    """Strip leading whitespace per line so Markdown never emits <pre><code> blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _reset_scenario_slider() -> None:
    """Reset the scenario adjustment slider inside an on_click callback."""
    st.session_state["forecast_rain_slider"] = 0


def _tier_palette(category: str) -> tuple[str, str]:
    """Return (accent_hex, soft_bg_rgba) matching BhujalDrishti depth tiers."""
    if category == "Shallow":
        return "#13877F", "rgba(19, 135, 127, 0.12)"
    if category == "Moderate":
        return "#D9A044", "rgba(217, 160, 68, 0.15)"
    if category == "Deep":
        return "#D75C5C", "rgba(215, 92, 92, 0.14)"
    return "#64748B", "rgba(100, 116, 139, 0.12)"


def _format_float(val: object, suffix: str = "", precision: int = 1) -> str:
    try:
        if val is None or pd.isna(val):
            return "Unavailable"
        return f"{float(val):.{precision}f}{suffix}"
    except (TypeError, ValueError):
        return "Unavailable"


def render_forecast_screen(df: pd.DataFrame, models: dict) -> None:
    """Render the simplified Groundwater Forecast screen."""
    current_theme = get_current_theme()
    metadata = models.get("metadata", {})
    forecast_m = get_model_metrics(metadata)
    unc_m = get_uncertainty_metrics(metadata)
    horizon_stats = get_horizon_stats(metadata)
    test_horizon = horizon_stats.get(
        "test",
        {"mean_days": 86.0, "median_days": 92.0, "min_days": 41.0, "max_days": 130.0},
    )
    eval_period = metadata.get("evaluation_period", {})
    test_samples = int(eval_period.get("test_sample_count", 88))
    val_samples = int(eval_period.get("val_sample_count", 85))
    nominal_cov = 80
    test_cov = float(unc_m.get("coverage_pct", 59.09))
    mean_width = float(unc_m.get("average_width_m", 3.69))
    upper_cal_margin = float(unc_m.get("calibrated_upper_margin_m", 3.82))
    upper_cal_cov = float(unc_m.get("calibrated_upper_test_coverage_pct", 93.18))

    # Dynamically compute held-out validation dataset coverage when available
    val_dataset = build_validation_dataset()
    live_cov = (
        round(float(val_dataset["within_q10_q90"].mean() * 100.0), 2)
        if not val_dataset.empty
        else test_cov
    )

    station_counts = df.groupby("station").size()
    all_stations = sorted(station_counts.index.tolist())
    eligible_stations = get_eligible_forecast_stations(df, min_obs=MIN_FORECAST_OBSERVATIONS)
    ineligible_stations = [s for s in all_stations if s not in eligible_stations]
    n_eligible = len(eligible_stations)
    n_total = len(all_stations)

    # 1. Compact Header
    st.markdown(
        _compact_html(
            f"""
            <div class="forecast-compact-header">
                <div class="forecast-header-left">
                    <h1 class="forecast-page-title">Groundwater Forecast</h1>
                    <p class="forecast-page-subtitle">Next survey prediction (approximately quarterly) based on historical well measurements.</p>
                </div>
                <div class="forecast-header-pills">
                    <span class="forecast-pill">{svg_icon("activity", 13)} Gradient Boosting</span>
                    <span class="forecast-pill forecast-pill-muted">{n_eligible} of {n_total} stations eligible (≥{MIN_FORECAST_OBSERVATIONS} measurements)</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if not eligible_stations:
        st.warning("No monitoring stations meet the minimum historical measurement threshold (≥ 10 records).")
        return

    # 2. Synchronized Selection-Only Station Selector & Plain-Language Context Strip
    pending_station = st.session_state.pop("_pending_forecast_station", None)
    ineligible_shared_note = None
    if pending_station in eligible_stations:
        st.session_state["forecast_station_select"] = pending_station
    elif st.session_state.get("_screen_changed_on_render"):
        shared_st = st.session_state.get("shared_selected_station")
        if shared_st in eligible_stations:
            st.session_state["forecast_station_select"] = shared_st
        elif shared_st and shared_st in ineligible_stations:
            ineligible_shared_note = (
                f"{shared_st} has fewer than {MIN_FORECAST_OBSERVATIONS} records and is ineligible for forecasting."
            )

    if st.session_state.get("forecast_station_select") not in eligible_stations:
        st.session_state["forecast_station_select"] = eligible_stations[0]

    ctrl_col1, ctrl_col2 = st.columns([1.15, 2.2], gap="medium")
    with ctrl_col1:
        station_sel = st.selectbox(
            "Monitoring Station",
            eligible_stations,
            key="forecast_station_select",
            filter_mode=None,
            help=(
                f"Forecasting supports {n_eligible} of {n_total} stations with at least "
                f"{MIN_FORECAST_OBSERVATIONS} historical measurements. "
                + (
                    f"Not eligible (<{MIN_FORECAST_OBSERVATIONS} measurements): {', '.join(ineligible_stations)}."
                    if ineligible_stations
                    else ""
                )
            ),
        )
        st.session_state["shared_selected_station"] = station_sel
        if ineligible_shared_note:
            st.caption(ineligible_shared_note)

    latest_all = get_latest_per_station(df)
    station_df = df[df["station"] == station_sel].sort_values("date").copy()
    latest_row_df = latest_all[latest_all["station"] == station_sel]
    if latest_row_df.empty or station_df.empty:
        st.error(f"Missing station history for {station_sel}.")
        return
    latest_record = latest_row_df.iloc[0]

    rain_factor = int(st.session_state.get("forecast_rain_slider", 0))
    base_res = predict_next_observation(models, latest_record, rain_factor=0.0)
    pred_val = float(base_res["pred_val"])
    lower_b = float(base_res["lower_b"])
    upper_b = float(base_res["upper_b"])
    pred_q10 = float(base_res["pred_q10"])
    pred_q90 = float(base_res["pred_q90"])
    interval_width = max(0.0, upper_b - lower_b)

    obs_val = float(latest_record["gw_level_mbgl"])
    obs_date = pd.to_datetime(latest_record["date"])
    obs_date_str = obs_date.strftime("%d %b %Y")
    n_obs = int(len(station_df))
    median_days = int(round(test_horizon["median_days"]))
    pred_date = obs_date + pd.Timedelta(days=median_days)
    pred_date_str = pred_date.strftime("%b %Y")

    delta_obs = pred_val - obs_val
    if delta_obs > 0.05:
        delta_text = f"+{delta_obs:.2f} m deeper (est.)"
        delta_cls = "forecast-delta-deeper"
    elif delta_obs < -0.05:
        delta_text = f"{abs(delta_obs):.2f} m shallower (est.)"
        delta_cls = "forecast-delta-shallower"
    else:
        delta_text = f"{abs(delta_obs):.2f} m minimal change"
        delta_cls = "forecast-delta-neutral"

    pred_tier_lbl, _, _ = get_depth_tier(pred_val)
    pred_cat = get_depth_tier_category(pred_val)
    tier_hex, tier_bg = _tier_palette(pred_cat)

    rain_90 = latest_record.get("rainfall_idw_sum_90d")
    rain_365 = latest_record.get("rainfall_idw_sum_365d")
    pe_365 = latest_record.get("potential_evaporation_mm_sum_365d")
    is_extrap = bool(latest_record.get("is_rainfall_extrapolated", 0)) or (
        station_sel in EXTRAPOLATED_STATIONS
    )
    rain_grid_label = "IMD grid (extrapolated)" if is_extrap else "IMD local grid"

    with ctrl_col2:
        st.markdown(
            _compact_html(
                f"""
                <div class="forecast-context-strip">
                    <div class="forecast-ctx-item">
                        <span class="forecast-ctx-lbl">Historical Measurements</span>
                        <span class="forecast-ctx-val">{n_obs} measurements</span>
                        <span class="forecast-ctx-sub">Last date: {obs_date_str}</span>
                    </div>
                    <div class="forecast-ctx-item">
                        <span class="forecast-ctx-lbl">Recent Rainfall (90d)</span>
                        <span class="forecast-ctx-val">{_format_float(rain_90, ' mm', 1)}</span>
                        <span class="forecast-ctx-sub">{rain_grid_label}</span>
                    </div>
                    <div class="forecast-ctx-item">
                        <span class="forecast-ctx-lbl">Annual Rainfall (365d)</span>
                        <span class="forecast-ctx-val">{_format_float(rain_365, ' mm', 0)}</span>
                        <span class="forecast-ctx-sub">Evaporation (365d): {_format_float(pe_365, ' mm', 0)}</span>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        _compact_html(
            f"""
            <p class="forecast-temporal-caption">
                {svg_icon("clock", 13)} <span>Anchored on the last measurement (<b>{obs_date_str}</b>, 1996–2023 records): Next survey prediction (approximately quarterly), not a present-day groundwater level.</span>
            </p>
            """
        ),
        unsafe_allow_html=True,
    )

    # 3. Prediction Summary & Side-by-Side Depth Illustration
    sum_col, svg_col = st.columns([1.28, 1.0], gap="large")

    with sum_col:
        st.markdown(
            _compact_html(
                f"""
                <div class="forecast-summary-panel">
                    <div class="forecast-summary-top">
                        <div>
                            <div class="forecast-card-eyebrow">Predicted Groundwater Depth · {station_sel}</div>
                            <div class="forecast-depth-hero">
                                <span class="forecast-depth-number">{pred_val:.2f}</span>
                                <span class="forecast-depth-unit">m MBGL</span>
                            </div>
                        </div>
                        <div class="forecast-badge-stack">
                            <span class="forecast-delta-pill {delta_cls}">{delta_text}</span>
                            <span class="forecast-tier-pill" style="color: {tier_hex}; background: {tier_bg}; border-color: {tier_hex};">{pred_tier_lbl}</span>
                        </div>
                    </div>
                    <div class="forecast-mini-grid">
                        <div class="forecast-mini-card">
                            <span class="forecast-mini-lbl">Last Measured Depth</span>
                            <span class="forecast-mini-val">{obs_val:.2f} m MBGL</span>
                            <span class="forecast-mini-sub">Measured on {obs_date_str}</span>
                        </div>
                        <div class="forecast-mini-card">
                            <span class="forecast-mini-lbl">Estimated Prediction Range</span>
                            <span class="forecast-mini-val">{lower_b:.2f} – {upper_b:.2f} m</span>
                            <span class="forecast-mini-sub">Spread: {interval_width:.2f} m (statistical range)</span>
                        </div>
                        <div class="forecast-mini-card">
                            <span class="forecast-mini-lbl">Expected Survey Period</span>
                            <span class="forecast-mini-val">~{median_days}d ({pred_date_str})</span>
                            <span class="forecast-mini-sub">Next survey prediction (approx. quarterly)</span>
                        </div>
                        <div class="forecast-mini-card">
                            <span class="forecast-mini-lbl">Forecasting Model</span>
                            <span class="forecast-mini-val">Gradient Boosting</span>
                            <span class="forecast-mini-sub">Test MAE {forecast_m['mae']:.2f} m, R² {forecast_m['r2']:.3f}</span>
                        </div>
                    </div>
                    <div class="forecast-summary-footnote">
                        Shallower predicted depth is an estimate only—not confirmed recovery or an official CGWB groundwater classification.
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        nav_b1, nav_b2 = st.columns(2, gap="small")
        with nav_b1:
            if st.button(
                "Locate on Map",
                key="forecast_nav_map_btn",
                use_container_width=True,
            ):
                st.session_state["shared_selected_station"] = station_sel
                st.session_state["_pending_map_station"] = station_sel
                navigate_to("Groundwater Map")
        with nav_b2:
            if st.button(
                "Generate Advisory",
                key="forecast_nav_ds_btn",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["shared_selected_station"] = station_sel
                st.session_state["ds_ai_station_selector"] = station_sel
                st.session_state["ds_selected_station_persist"] = station_sel
                navigate_to("Decision Support")

    with svg_col:
        render_depth_comparison_svg(
            observed_mbgl=obs_val,
            predicted_mbgl=pred_val,
            obs_date_str=obs_date_str,
            theme=current_theme,
        )

    # 4. Two Focused Tabs (Groundwater Forecast | Model Validation)
    tab_forecast, tab_validation = st.tabs(
        [
            "Groundwater Forecast",
            "Model Validation",
        ]
    )

    # -----------------------------------------------------------------
    # TAB 1: Groundwater Forecast
    # -----------------------------------------------------------------
    with tab_forecast:
        station_years = sorted(station_df["date"].dt.year.unique().tolist())
        min_yr, max_yr = int(min(station_years)), int(max(station_years))

        f_col1, f_col2 = st.columns([1.8, 1.2], gap="medium")
        with f_col1:
            if min_yr < max_yr:
                yr_range = st.slider(
                    "Shown History Years",
                    min_value=min_yr,
                    max_value=max_yr,
                    value=(min_yr, max_yr),
                    key=f"fc_hist_yr_{station_sel}",
                    help="Zoom in on specific historical measurement years.",
                )
            else:
                yr_range = (min_yr, max_yr)
        with f_col2:
            st.caption(
                f"{n_obs} historical measurements ({min_yr}–{max_yr}). Dashed line places the next survey prediction at a ~{median_days}d offset (not a fixed survey date)."
            )

        filtered_station_df = station_df[
            (station_df["date"].dt.year >= yr_range[0])
            & (station_df["date"].dt.year <= yr_range[1])
        ].copy()
        if filtered_station_df.empty:
            filtered_station_df = station_df.copy()

        scen_overlay_val = None
        if rain_factor != 0:
            scen_res_overlay = predict_next_observation(models, latest_record, rain_factor=float(rain_factor))
            scen_overlay_val = float(scen_res_overlay["pred_val"])

        render_plotly_forecast_history(
            station_df=filtered_station_df,
            station_name=station_sel,
            pred_val=pred_val,
            lower_b=lower_b,
            upper_b=upper_b,
            pred_date=pred_date,
            scenario_val=scen_overlay_val,
            rain_factor=rain_factor,
            median_days=median_days,
            theme=current_theme,
        )

        st.markdown(
            _compact_html(
                f"""
                <div class="forecast-unc-warning">
                    <b>{svg_icon("alert", 14)} Prediction Range Reliability:</b>
                    The estimated prediction range contained <b>{live_cov:.2f}%</b> of held-out observations, below its intended <b>{nominal_cov}%</b> target. Treat the predicted depth ({pred_val:.2f} m) and range ({lower_b:.2f}–{upper_b:.2f} m) as planning estimates rather than guaranteed water recovery.
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        render_cqr_calibration_expander()

        with st.expander("Climate & Moisture Stress Check (Hypothetical Evaporation Sensitivity)", expanded=False):
            st.caption("Explore how hypothetical changes in recent ERA5-Land evaporation demand shift the forecasting model's output.")

            s_ctrl1, s_ctrl2 = st.columns([3.0, 1.0], gap="medium")
            with s_ctrl1:
                rain_factor = int(
                    st.slider(
                        "Moisture / Evaporative Stress Adjustment (%)",
                        min_value=-50,
                        max_value=50,
                        value=int(st.session_state.get("forecast_rain_slider", 0)),
                        step=5,
                        key="forecast_rain_slider",
                        help="Negative % increases recent evaporation demand (drier stress); positive % reduces evaporation demand.",
                    )
                )
            with s_ctrl2:
                st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
                st.button(
                    "Reset Scenario (0%)",
                    key="forecast_reset_scenario_btn",
                    on_click=_reset_scenario_slider,
                    use_container_width=True,
                )

            scen_res = predict_next_observation(models, latest_record, rain_factor=float(rain_factor))
            pred_scen = float(scen_res["pred_val"])
            scen_lower = float(scen_res["lower_b"])
            scen_upper = float(scen_res["upper_b"])
            net_delta = pred_scen - pred_val
            pe_mult = max(0.0, 1.0 - (rain_factor / 100.0))

            pe_90_base = latest_record.get("potential_evaporation_mm_sum_90d")
            pe_365_base = latest_record.get("potential_evaporation_mm_sum_365d")
            pe_90_scaled = (float(pe_90_base) * pe_mult) if pd.notna(pe_90_base) else None
            pe_365_scaled = (float(pe_365_base) * pe_mult) if pd.notna(pe_365_base) else None

            if net_delta > 0.01:
                shift_lbl = f"+{net_delta:.2f} m deeper"
                shift_color = "#D75C5C"
            elif net_delta < -0.01:
                shift_lbl = f"{abs(net_delta):.2f} m shallower"
                shift_color = "#13877F"
            else:
                shift_lbl = "0.00 m (Baseline)"
                shift_color = "var(--blue-accent)"

            st.markdown(
                _compact_html(
                    f"""
                    <div class="scenario-comparison-grid">
                        <div class="scenario-card">
                            <div class="scenario-card-eyebrow">Baseline Prediction (0%)</div>
                            <div class="scenario-card-val">{pred_val:.2f} m</div>
                            <div class="scenario-card-sub">Evaporation multiplier: 1.00× (archive input)</div>
                        </div>
                        <div class="scenario-card">
                            <div class="scenario-card-eyebrow">Scenario Prediction ({rain_factor:+d}%)</div>
                            <div class="scenario-card-val" style="color: var(--teal-accent);">{pred_scen:.2f} m</div>
                            <div class="scenario-card-sub">Range: {scen_lower:.2f}–{scen_upper:.2f} m | Mult: {pe_mult:.2f}×</div>
                        </div>
                        <div class="scenario-card">
                            <div class="scenario-card-eyebrow">Predicted Difference</div>
                            <div class="scenario-card-val" style="color: {shift_color};">{shift_lbl}</div>
                            <div class="scenario-card-sub">90d Evap: {_format_float(pe_90_base, '', 1)} → {_format_float(pe_90_scaled, ' mm', 1)} | 365d: {_format_float(pe_365_base, '', 0)} → {_format_float(pe_365_scaled, ' mm', 0)}</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            curve_df = compute_sensitivity_curve(models, latest_record)
            render_plotly_sensitivity_curve(
                curve_df=curve_df,
                active_factor=rain_factor,
                baseline_val=pred_val,
                station_name=station_sel,
                theme=current_theme,
            )

            st.caption(
                "What-if input check: Scales recent 90-day and 365-day ERA5-Land potential evaporation inputs only (raw rainfall is unchanged). Not a physical aquifer simulation or weather forecast."
            )

        with st.expander("Scientific Methodology, Data Sources & References", expanded=False):
            render_pipeline_architecture_svg(theme=current_theme)
            st.markdown(
                f"""
- **Data Sources**: CGWB well records (`1996–2023`, `680` rows across `11` stations), Copernicus **ERA5-Land** climate reanalysis, **ISRIC SoilGrids v2.0**, and **IMD** `0.25°` rainfall context.
- **16 Model Inputs**: Latest water depth (`gwl_current`), seasonal month/quarter cycles, 7 SoilGrids topsoil/subsoil properties, and 4 ERA5-Land temperature & evaporation variables. Station coordinates are excluded to limit spatial overfitting.
- **Station Eligibility**: Requires `>= {MIN_FORECAST_OBSERVATIONS}` measurements (`{n_eligible}` of `{n_total}` stations qualify).
- **Survey Horizon**: Predicts the next quarterly manual survey (`test median {median_days}d`, `range {int(test_horizon['min_days'])}–{int(test_horizon['max_days'])}d`), not an exact calendar date.
- **Spatial Limit**: Leave-One-Station-Out validation yielded `R² = 0.022`, so predictions apply only to monitored wells rather than unmonitored villages.
- **References**: [CGWB India](https://cgwb.gov.in/) · [IMD Pune](https://www.imdpune.gov.in/) · [ERA5-Land](https://cds.climate.copernicus.eu/) · [ISRIC SoilGrids](https://www.isric.org/explore/soilgrids) · [USGS Groundwater](https://www.usgs.gov/special-topics/water-science-school) · [UNESCO WWDR 2022](https://www.unesco.org/reports/wwdr/2022/en)
"""
            )

    # -----------------------------------------------------------------
    # TAB 2: Model Validation (Historical Backtesting & External Validation)
    # -----------------------------------------------------------------
    with tab_validation:
        st.markdown("#### Historical Held-Out Validation (2019–2023 Backtesting)")
        st.caption(
            "Reproduces predictions from the frozen Gradient Boosting model on held-out observations strictly separated after the 2018 training/validation cutoff."
        )

        leak_audit = run_temporal_leakage_audit()
        if not val_dataset.empty:
            val_stations = sorted(val_dataset["station_name"].unique().tolist())
            val_options = [f"All Held-Out Stations (n={len(val_dataset)})"] + all_stations
            if st.session_state.get("fc_val_station_select") not in val_options:
                st.session_state["fc_val_station_select"] = (
                    station_sel if station_sel in val_stations else val_options[0]
                )

            all_target_dates = sorted(val_dataset["target_observation_date"].dt.date.unique().tolist())
            vf1, vf2 = st.columns([1.2, 1.8], gap="medium")
            with vf1:
                val_scope = st.selectbox(
                    "Validation Station Scope",
                    options=val_options,
                    key="fc_val_station_select",
                    filter_mode=None,
                )
            with vf2:
                if len(all_target_dates) > 1:
                    date_window = st.slider(
                        "Held-Out Target Date Range",
                        min_value=all_target_dates[0],
                        max_value=all_target_dates[-1],
                        value=(all_target_dates[0], all_target_dates[-1]),
                        format="YYYY-MM-DD",
                        key="fc_val_date_range",
                    )
                else:
                    date_window = (all_target_dates[0], all_target_dates[-1])

            if val_scope.startswith("All Held-Out Stations"):
                sub_val = val_dataset.copy()
                scope_kind = "Overall Held-Out Test Cohort"
            else:
                sub_val = val_dataset[val_dataset["station_name"] == val_scope].copy()
                scope_kind = f"Station Subset ({val_scope})"

            sub_val = sub_val[
                (sub_val["target_observation_date"].dt.date >= date_window[0])
                & (sub_val["target_observation_date"].dt.date <= date_window[1])
            ].copy()

            agg_stats = compute_validation_metrics(val_dataset)
            sub_stats = compute_validation_metrics(sub_val)

            if sub_stats["n"] == 0:
                st.info(
                    f"{val_scope} has 0 held-out measurements in the selected 2019–2023 test range (some stations ended records prior to 2019)."
                )
            else:
                # 1. Actual vs Predicted Line Chart (Solid Teal Actual vs Dashed Amber Predicted)
                render_plotly_validation_timeseries(sub_val, val_scope, theme=current_theme)

                # 2. Individual Held-Out Prediction Verification
                st.markdown("##### Individual Prediction Verification")
                sub_sorted = sub_val.sort_values(
                    ["target_observation_date", "station_name"], ascending=[False, True]
                ).reset_index(drop=True)
                obs_labels = [
                    f"{r['station_name']} · {pd.to_datetime(r['target_observation_date']).strftime('%Y-%m-%d')} "
                    f"(Anchor: {pd.to_datetime(r['prediction_cutoff_date']).strftime('%Y-%m-%d')})"
                    for _, r in sub_sorted.iterrows()
                ]
                chosen_obs_label = st.selectbox(
                    "Select Held-Out Target Observation",
                    options=obs_labels,
                    index=0,
                    key=f"fc_val_obs_pick_{val_scope}",
                    filter_mode=None,
                )
                picked_idx = obs_labels.index(chosen_obs_label)
                picked_row = sub_sorted.iloc[picked_idx]

                anchor_dt = pd.to_datetime(picked_row["prediction_cutoff_date"]).strftime("%Y-%m-%d")
                target_dt = pd.to_datetime(picked_row["target_observation_date"]).strftime("%Y-%m-%d")
                anchor_d_m = float(picked_row.get("anchor_depth_mbgl", picked_row["persistence_pred"]))
                actual_d_m = float(picked_row["actual_observed_depth"])
                pred_d_m = float(picked_row["predicted_depth"])
                abs_err_m = float(picked_row["absolute_error"])
                dir_ok = bool(picked_row.get("direction_matched", False))
                obs_chg = actual_d_m - anchor_d_m
                pred_chg = pred_d_m - anchor_d_m

                ic1, ic2, ic3, ic4 = st.columns(4, gap="small")
                ic1.metric("Station", str(picked_row["station_name"]), f"ID: {picked_row['station_id']}", delta_color="off", delta_arrow="off")
                ic2.metric("Forecast Anchor Date", anchor_dt, f"Anchor depth: {anchor_d_m:.2f} m", delta_color="off", delta_arrow="off")
                ic3.metric("Target Observation Date", target_dt, f"q10–q90: {picked_row['lower_quantile_q10']:.2f}–{picked_row['upper_quantile_q90']:.2f} m", delta_color="off", delta_arrow="off")
                ic4.metric(
                    "Direction Match",
                    "Matched" if dir_ok else "Missed",
                    f"Obs {obs_chg:+.2f} m | Pred {pred_chg:+.2f} m",
                    delta_color="normal" if dir_ok else "inverse",
                    delta_arrow="off",
                )

                ic5, ic6, ic7 = st.columns(3, gap="small")
                ic5.metric("Predicted Depth (GB)", f"{pred_d_m:.2f} m MBGL")
                ic6.metric("Actual CGWB Depth", f"{actual_d_m:.2f} m MBGL")
                ic7.metric(
                    "Absolute Prediction Error",
                    f"{abs_err_m:.2f} m",
                    f"Persistence err: {abs(actual_d_m - anchor_d_m):.2f} m",
                    delta_color="off",
                    delta_arrow="off",
                )

                # 3. Model Performance: Overall vs Station-Specific & Baselines
                st.markdown("##### Model Performance: Overall Cohort vs. Selected Scope")
                st.caption(
                    "Overall test metrics evaluate all 88 chronological held-out samples (2019–2023); station-specific metrics summarize only the selected station/date filter."
                )

                ok1, ok2, ok3, ok4, ok5 = st.columns(5, gap="small")
                ok1.metric("Selected Scope", f"n = {sub_stats['n']}", f"Overall cohort: n = {agg_stats['n']}", delta_color="off", delta_arrow="off")
                if sub_stats["meaningful"]:
                    ok2.metric("MAE (Selected)", f"{sub_stats['mae']:.3f} m", f"Overall MAE: {agg_stats['mae']:.3f} m", delta_color="off", delta_arrow="off")
                    ok3.metric("RMSE (Selected)", f"{sub_stats['rmse']:.3f} m", f"Overall RMSE: {agg_stats['rmse']:.3f} m", delta_color="off", delta_arrow="off")
                    r2_txt = f"{sub_stats['r2']:.3f}" if sub_stats.get("r2") is not None else "N/A"
                    ok4.metric("R² (Selected)", r2_txt, f"Overall R²: {agg_stats['r2']:.3f}", delta_color="off", delta_arrow="off")
                else:
                    ok2.metric("MAE (Selected)", f"{sub_stats.get('mae', 0.0):.3f} m", f"Overall MAE: {agg_stats['mae']:.3f} m", delta_color="off", delta_arrow="off")
                    ok3.metric("RMSE (Selected)", "Insufficient n", sub_stats["reason"], delta_color="off", delta_arrow="off")
                    ok4.metric("R² (Selected)", "Not meaningful", "Requires n ≥ 10", delta_color="off", delta_arrow="off")
                dir_sel = f"{sub_stats['dir_acc_pct']:.1f}%" if sub_stats.get("dir_acc_pct") is not None else "N/A"
                ok5.metric(
                    "Direction Accuracy",
                    dir_sel,
                    f"Overall cohort: {agg_stats['dir_acc_pct']:.1f}%",
                    delta_color="off",
                    delta_arrow="off",
                )

                if not sub_stats["comparison"].empty:
                    st.markdown(f"**Comparison Against Persistence & Seasonal Baselines on Identical Samples (`n = {sub_stats['n']}`)**")
                    st.dataframe(sub_stats["comparison"], use_container_width=True, hide_index=True)

                vc1, vc2 = st.columns(2, gap="medium")
                with vc1:
                    render_plotly_validation_scatter(sub_val, val_scope, theme=current_theme)
                with vc2:
                    comp_df, _ = load_track_a_evaluation_tables()
                    if not comp_df.empty:
                        render_plotly_model_comparison(comp_df, metric_col="RMSE", theme=current_theme)

                forecast_est = models.get("forecast")
                feat_names = (
                    list(getattr(forecast_est, "feature_names_in_", []))
                    if forecast_est is not None
                    else []
                )
                imp_df = get_grouped_feature_importances(forecast_est, feat_names)
                if not imp_df.empty:
                    with st.expander("What Influences the Forecast? (Global Feature Importance)", expanded=False):
                        render_plotly_feature_importance(imp_df, theme=current_theme)
                        st.caption("Global split-gain importance across the 16 predictors; shows statistical association across training data, not causal hydrology.")

                with st.expander(f"Held-Out Validation Records ({len(sub_val)} rows)", expanded=False):
                    display_err = sub_sorted[
                        [
                            "station_id",
                            "station_name",
                            "prediction_cutoff_date",
                            "target_observation_date",
                            "anchor_depth_mbgl",
                            "actual_observed_depth",
                            "predicted_depth",
                            "absolute_error",
                            "persistence_pred",
                            "direction_matched",
                        ]
                    ].copy()
                    display_err["prediction_cutoff_date"] = display_err["prediction_cutoff_date"].dt.strftime("%Y-%m-%d")
                    display_err["target_observation_date"] = display_err["target_observation_date"].dt.strftime("%Y-%m-%d")
                    st.dataframe(display_err, use_container_width=True, hide_index=True, height=250)

                csv_payload = format_validation_download_csv(sub_sorted)
                st.download_button(
                    label=f"Download Validation Results CSV ({len(sub_sorted)} rows)",
                    data=csv_payload,
                    file_name="bhujaldrishti_model_validation_results.csv",
                    mime="text/csv",
                    key="fc_val_download_csv",
                )

        # 4. Expandable Evaluation Methodology & Leakage Prevention
        with st.expander("Evaluation Methodology, Chronological Split & Leakage Prevention", expanded=False):
            audit_flag = "Verified (0 crossings)" if leak_audit.get("passed") else "Check required"
            st.markdown(
                f"""
- **Strict Chronological Split ({audit_flag})**:
  - **Training (`n = {leak_audit.get('train_n', 417)}`)**: `{leak_audit.get('train_window', '1996–2014')}`
  - **Validation (`n = {leak_audit.get('val_n', 85)}`)**: `{leak_audit.get('val_window', '2015–2018')}` (used for hyperparameter & model selection)
  - **Held-Out Test (`n = {leak_audit.get('test_n', 88)}`)**: `{leak_audit.get('test_window', '2019–2023')}`
- **Leakage Controls**: Forward target dates and `days_to_next_obs` are excluded from the 16 `H09_soil_climate_compact` predictors; `A_gradient_boosting.joblib` predictions on `purandar_experimental_test.csv` reproduce `reports/v2/uncertainty_aware_predictions.csv` cleanly without retraining on test observations.
- **Historical Backtesting vs. Operational Validity**: Good agreement or visual alignment on historical 2019–2023 test records does not guarantee accuracy under future extreme droughts, changed pumping regimes, or post-2023 conditions; the q10–q90 range covered **{live_cov:.2f}%** of test observations vs. its **{nominal_cov}%** target.
"""
            )

        # 5. Independent External Validation (Post-2023 CGWB / GSDA Check)
        st.markdown("##### External Validation (Independent Post-Cutoff CGWB / GSDA Measurements)")
        ext_res = build_external_validation_table(df, models)
        if ext_res.get("has_external_records"):
            st.success(ext_res.get("status_message", ext_res["audit_summary"]))
        else:
            st.warning(ext_res.get("status_message", "External validation pending — subsequent verified measurements unavailable."))
        with st.expander("Inspect Official CGWB Station Matching Registry", expanded=False):
            st.caption(ext_res["audit_summary"])
            st.dataframe(ext_res["table"], use_container_width=True, hide_index=True, height=250)
