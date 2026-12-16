"""Conservation Advisory screen for BhujalDrishti.

Plain-language, station-specific groundwater advisory combining historical CGWB
measurements, satellite/gridded environmental indicators, deterministic suitability
rules, optional Gemini plain-language/Marathi explanations, and bilingual PDF export.
"""
from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from components.home_sections import load_local_image_meta, load_source_manifest
from components.icons import svg_icon
from services.data_loader import get_depth_tier_category
from services.gemini_service import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LIMITATIONS,
    MANDATORY_FIELD_VERIFICATION_STATEMENT,
    MARATHI_FIELD_VERIFICATION_STATEMENT,
    MARATHI_LIMITATIONS,
    compute_station_cache_key,
    generate_station_advisory,
    get_configured_model_id,
)
from services.pdf_service import build_advisory_pdf_bytes
from services.station_context import (
    assemble_station_context,
    evaluate_station_suitability_rules,
)


def _compact_html(raw: str) -> str:
    """Strip leading whitespace per line so Markdown never emits <pre><code> blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _fmt_metric(val: Any, suffix: str = "", precision: int = 1) -> str:
    try:
        if val is None or pd.isna(val):
            return "Unavailable"
        return f"{float(val):.{precision}f}{suffix}"
    except (TypeError, ValueError):
        return "Unavailable"


def render_ai_station_advisory_section(
    df: pd.DataFrame,
    models: dict | None = None,
    initial_station: str | None = None,
) -> None:
    """Render the plain-language, bilingual Conservation Advisory workbench."""
    all_stations = sorted(df["station"].dropna().unique().tolist())
    if not all_stations:
        st.info("No monitoring station data available.")
        return

    if (
        st.session_state.get("_screen_changed_on_render")
        and st.session_state.get("shared_selected_station") in all_stations
    ):
        st.session_state["ds_ai_station_selector"] = st.session_state["shared_selected_station"]
        st.session_state["ds_selected_station_persist"] = st.session_state["shared_selected_station"]

    if (
        "ds_ai_station_selector" in st.session_state
        and st.session_state["ds_ai_station_selector"] in all_stations
    ):
        default_idx = all_stations.index(st.session_state["ds_ai_station_selector"])
    elif (
        "ds_selected_station_persist" in st.session_state
        and st.session_state["ds_selected_station_persist"] in all_stations
    ):
        default_idx = all_stations.index(st.session_state["ds_selected_station_persist"])
    elif (
        "shared_selected_station" in st.session_state
        and st.session_state["shared_selected_station"] in all_stations
    ):
        default_idx = all_stations.index(st.session_state["shared_selected_station"])
    elif initial_station and initial_station in all_stations:
        default_idx = all_stations.index(initial_station)
    else:
        default_idx = 0

    model_id = get_configured_model_id() or DEFAULT_GEMINI_MODEL
    if "ds_ai_advisory_cache" not in st.session_state:
        st.session_state["ds_ai_advisory_cache"] = {}

    # Top controls: Station selector | Language + Generate Advisory (strictly 2 columns for test compatibility)
    ctrl_col, btn_col = st.columns([1.5, 1.3], gap="medium")
    with ctrl_col:
        selected_st = st.selectbox(
            "Monitoring Station",
            options=all_stations,
            index=default_idx,
            key="ds_ai_station_selector",
            filter_mode=None,
            help="Choose a monitoring well in Purandar Taluka.",
        )
        st.session_state["ds_selected_station_persist"] = selected_st
        st.session_state["shared_selected_station"] = selected_st

    with btn_col:
        selected_lang = st.radio(
            "Advisory Language",
            options=["English", "Marathi"],
            horizontal=True,
            key="ds_advisory_language",
            format_func=lambda x: "English" if x == "English" else "मराठी (Marathi)",
        )

    cache_key = compute_station_cache_key(
        selected_st,
        df,
        models=models,
        model_id=model_id,
        language=selected_lang,
    )
    is_cached = cache_key in st.session_state["ds_ai_advisory_cache"]

    act_col1, act_col2 = st.columns([1.2, 1.6], gap="medium")
    with act_col1:
        if not is_cached:
            btn_clicked = st.button(
                "Generate Advisory",
                key=f"ds_btn_gen_{selected_st}",
                type="primary",
                use_container_width=True,
            )
        else:
            btn_clicked = st.button(
                "Refresh Advisory",
                key=f"ds_btn_regen_{selected_st}",
                type="secondary",
                use_container_width=True,
            )

    if btn_clicked:
        with st.spinner(f"Preparing {selected_lang} advisory for {selected_st}..."):
            call_kwargs = {"models": models, "model_id": model_id}
            if selected_lang != "English":
                call_kwargs["language"] = selected_lang
            advisory_data = generate_station_advisory(selected_st, df, **call_kwargs)
            st.session_state["ds_ai_advisory_cache"][cache_key] = advisory_data
            is_cached = True

    station_ctx = assemble_station_context(selected_st, df, models=models)
    rule_eval = evaluate_station_suitability_rules(station_ctx, language=selected_lang)

    cached_advisory = st.session_state["ds_ai_advisory_cache"].get(cache_key)
    is_ai_assisted = bool(cached_advisory and not cached_advisory.get("is_fallback", True))
    source_mode = "AI-assisted" if is_ai_assisted else "Rule-based"
    badge_cls = "ds-source-ai" if is_ai_assisted else "ds-source-rule"
    is_mr = selected_lang == "Marathi"

    t = station_ctx["telemetry"]
    clim = station_ctx["climate_and_rainfall"]
    terr = station_ctx["terrain"]
    soil = station_ctx["soil"]
    geo = station_ctx["geospatial"]
    fc = station_ctx["ml_forecast"]
    hist = station_ctx["historical_stats"]
    rec = station_ctx["observation_recency"]

    obs_depth = t.get("observed_depth_mbgl")
    obs_date = t.get("observation_date", "Unknown")
    n_obs = t.get("total_station_records", 0)
    obs_val_str = f"{obs_depth:.2f} m" if obs_depth is not None else "Unavailable"

    if fc.get("is_available"):
        pred_val = fc["predicted_next_depth_mbgl"]
        pred_val_str = f"{pred_val:.2f} m"
        pred_sub_str = f"Estimated range: {fc['lower_bound_mbgl']:.2f}–{fc['upper_bound_mbgl']:.2f} m"
        delta_m = (pred_val - obs_depth) if obs_depth is not None else None
        if delta_m is not None and abs(delta_m) > 0.05:
            chg_dir = "shallower" if delta_m < 0 else "deeper"
            chg_val_str = f"{abs(delta_m):.2f} m {chg_dir}"
            chg_sub_str = "Estimated change only (not confirmed)"
        else:
            chg_val_str = "0.00 m"
            chg_sub_str = "Minimal expected change"
    else:
        pred_val_str = "Unavailable"
        pred_sub_str = fc.get("reason", "Requires ≥10 measurements")
        chg_val_str = "—"
        chg_sub_str = "Forecast ineligible"

    # 3. Three compact metrics: Last measured depth, predicted depth, expected change
    st.markdown(
        _compact_html(
            f"""
            <div class="ds-metrics-strip">
                <div class="ds-metric-box">
                    <span class="ds-metric-lbl">Last Measured Depth</span>
                    <span class="ds-metric-val">{obs_val_str}</span>
                    <span class="ds-metric-sub">On {html.escape(obs_date)} ({n_obs} measurements)</span>
                </div>
                <div class="ds-metric-box">
                    <span class="ds-metric-lbl">Predicted Depth (Next Survey)</span>
                    <span class="ds-metric-val">{pred_val_str}</span>
                    <span class="ds-metric-sub">{html.escape(pred_sub_str)}</span>
                </div>
                <div class="ds-metric-box">
                    <span class="ds-metric-lbl">Expected Change</span>
                    <span class="ds-metric-val">{chg_val_str}</span>
                    <span class="ds-metric-sub">{html.escape(chg_sub_str)}</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Local conditions strip (Soil, Slope, Land Cover, Recent Rainfall)
    soil_str = f"{_fmt_metric(soil.get('clay_0_30_pct'), '%')} clay / {_fmt_metric(soil.get('sand_0_30_pct'), '%')} sand"
    slope_str = f"{_fmt_metric(terr.get('slope_deg'), '°', 2)} ({_fmt_metric(terr.get('elevation_m'), ' m', 0)})"
    lc_str = geo.get("worldcover_dominant_110m") or "Unavailable"
    rain_str = f"{_fmt_metric(clim.get('rain_90d_mm'), ' mm')} (90d) · {_fmt_metric(clim.get('rain_365d_mm'), ' mm', 0)} (365d)"

    st.markdown(
        _compact_html(
            f"""
            <div class="ds-local-strip">
                <div class="ds-local-item"><span class="ds-local-k">Topsoil (Satellite/Grid Est.)</span><span class="ds-local-v">{html.escape(soil_str)}</span></div>
                <div class="ds-local-item"><span class="ds-local-k">Slope &amp; Elevation (DEM Est.)</span><span class="ds-local-v">{html.escape(slope_str)}</span></div>
                <div class="ds-local-item"><span class="ds-local-k">Land Cover (ESA WorldCover)</span><span class="ds-local-v">{html.escape(lc_str)}</span></div>
                <div class="ds-local-item"><span class="ds-local-k">Recent Rainfall (IMD Grid)</span><span class="ds-local-v">{html.escape(rain_str)}</span></div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Assemble assessment summary + up to 4 normalized recommendations
    if is_ai_assisted and cached_advisory:
        assessment_summary = cached_advisory.get("advisory_summary", rule_eval["assessment_summary"])
        raw_actions = cached_advisory.get("recommended_actions", [])[:4]
        recommendations = [
            {
                "title": act.get("title", "Action"),
                "what_to_do": act.get("description", ""),
                "why_here": act.get("hydrogeological_rationale", ""),
                "what_to_check_first": act.get("preconditions_and_feasibility", ""),
                "visual_id": act.get("visual_id"),
                "visual_icon": act.get("visual_icon", "clipboard"),
            }
            for act in raw_actions
        ]
        limitations_list = cached_advisory.get("limitations_and_uncertainty", MARATHI_LIMITATIONS if is_mr else DEFAULT_LIMITATIONS)
    else:
        recommendations = rule_eval["considerations"][:4]
        assessment_summary = rule_eval["assessment_summary"]
        limitations_list = MARATHI_LIMITATIONS if is_mr else DEFAULT_LIMITATIONS

    # Station Assessment + concise Rule-based / AI-assisted indicator
    st.markdown(
        _compact_html(
            f"""
            <div class="ds-assessment-box">
                <div class="ds-assessment-head">
                    <span class="ds-assessment-title">{html.escape(selected_st)} · {'सारांश' if is_mr else 'Station Summary'}</span>
                    <span class="ds-source-pill {badge_cls}">{source_mode}</span>
                </div>
                <p class="ds-assessment-text">{html.escape(assessment_summary)}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Recommended Actions with verified educational images (where appropriate) or crisp icons
    st.markdown(f"#### {'शिफारस केलेली पावले' if is_mr else 'Recommended Actions'}")
    manifest = load_source_manifest()
    images_by_id = {img["id"]: img for img in manifest.get("images", [])}

    lbl_do = "काय करावे" if is_mr else "What to do"
    lbl_why = "येथेच का" if is_mr else "Why here"
    lbl_chk = "प्रथम काय तपासावे" if is_mr else "What to check first"

    for idx, item in enumerate(recommendations[:4], start=1):
        img_meta = images_by_id.get(item.get("visual_id") or "")
        media_html = ""
        if img_meta:
            img_data = load_local_image_meta(img_meta.get("local_path", ""))
            if img_data["uri"]:
                attr_txt = html.escape(img_meta.get("attribution", "Educational photo"))
                orig_url = html.escape(img_meta.get("original_url", "#"))
                media_html = (
                    f'<div class="ds-rec-media">'
                    f'<img src="{img_data["uri"]}" alt="{html.escape(img_meta.get("title", "Conservation example"))}" loading="lazy" />'
                    f'<div class="ds-rec-credit">Educational photo (not this station) · <a href="{orig_url}" target="_blank" rel="noopener noreferrer">{attr_txt}</a></div>'
                    f'</div>'
                )
        if not media_html:
            icon_svg = svg_icon(item.get("visual_icon", "clipboard"), size=24, cls="ui-icon ui-icon-accent")
            media_html = f'<div class="ds-rec-icon-box">{icon_svg}</div>'

        chk_line = (
            f'<div><b>{lbl_chk}:</b> {html.escape(item["what_to_check_first"])}</div>'
            if item.get("what_to_check_first")
            else ""
        )
        st.markdown(
            _compact_html(
                f"""
                <div class="ds-rec-row">
                    {media_html}
                    <div class="ds-rec-body">
                        <div class="ds-consideration-head">
                            <span class="ds-consideration-idx">{idx}</span>
                            <span class="ds-consideration-title">{html.escape(item['title'])}</span>
                        </div>
                        <p class="ds-consideration-rec"><b>{lbl_do}:</b> {html.escape(item['what_to_do'])}</p>
                        <div class="ds-rec-sub">
                            <div><b>{lbl_why}:</b> {html.escape(item['why_here'])}</div>
                            {chk_line}
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    # Expandable supporting data & sources
    with st.expander("Supporting Data & Sources" if not is_mr else "आधारभूत माहिती व स्रोत", expanded=False):
        trend = hist.get("trend", {})
        swing = hist.get("seasonal_swing", {})
        lc_counts = geo.get("worldcover_counts_110m") or {}
        lc_detail = ", ".join(f"{k}: {v}/9" for k, v in lc_counts.items()) if lc_counts else "Unavailable"

        trend_line = (
            f"{trend['slope_m_per_decade']:+.2f} m/decade ({trend['direction']})"
            if trend.get("available")
            else trend.get("reason", "Unavailable")
        )
        swing_line = (
            f"{swing['mean_recovery_m']:.2f} m average seasonal change ({swing['matched_years']} paired years)"
            if swing.get("available")
            else "No paired pre/post-monsoon measurements"
        )
        wris_line = (
            f"CGWB ID `{geo['wris_station_code']}` ({geo['wris_well_type']}, {geo['wris_well_depth_m']} m deep, {geo['wris_aquifer_type']})"
            if geo.get("wris_station_code")
            else "Historical station without active 2023 India-WRIS well metadata"
        )

        st.markdown(
            f"""
- **Historical Measurements (CGWB)**: {rec['status']} | Period `{hist.get('first_observation_date')} → {obs_date}` (range `{hist.get('min_depth_mbgl')}` to `{hist.get('max_depth_mbgl')}` m, mean `{hist.get('mean_depth_mbgl')}` m).
- **Long-Term & Seasonal Pattern**: {trend_line} · {swing_line}.
- **Satellite / Gridded Environmental Estimates**: ISRIC SoilGrids (`{_fmt_metric(soil.get('clay_0_30_pct'), '%')} clay`, `{_fmt_metric(soil.get('sand_0_30_pct'), '%')} sand`), SRTM DEM (`{_fmt_metric(terr.get('elevation_m'), ' m', 0)}`, `{_fmt_metric(terr.get('slope_deg'), '°', 2)}` slope), ERA5-Land PE (`{_fmt_metric(clim.get('pe_365d_mm'), ' mm/yr', 0)}`), ESA WorldCover 2021 ({lc_detail}), IMD Rainfall Grid (`{_fmt_metric(clim.get('rain_365d_mm'), ' mm/yr', 0)}`).
- **Official Well Registry & Data Gaps**: {wris_line}. {geo['drainage_network_status']} {geo['site_geology_status']}
"""
        )
        for idx, lim in enumerate(limitations_list, start=1):
            st.markdown(f"{idx}. {lim}")

    # Download Advisory PDF (live English or Marathi export matching current station + advisory)
    pdf_bytes = build_advisory_pdf_bytes(
        station_name=selected_st,
        language=selected_lang,
        source_mode=source_mode,
        context=station_ctx,
        assessment_summary=assessment_summary,
        recommendations=recommendations,
    )
    lang_tag = "mr" if is_mr else "en"
    with act_col2:
        st.download_button(
            label="Download Advisory PDF" if not is_mr else "सल्ला PDF डाउनलोड करा",
            data=pdf_bytes,
            file_name=f"bhujaldrishti_advisory_{selected_st.lower().replace(' ', '_')}_{lang_tag}.pdf",
            mime="application/pdf",
            key=f"ds_download_pdf_{selected_st}_{lang_tag}",
            use_container_width=True,
        )

    disc_text = MARATHI_FIELD_VERIFICATION_STATEMENT if is_mr else MANDATORY_FIELD_VERIFICATION_STATEMENT
    st.caption(disc_text)


def render_decision_support_screen(df: pd.DataFrame, models: dict | None = None) -> None:
    """Render simplified Conservation Advisory page."""
    if models is None:
        try:
            from services.model_service import load_models

            models = load_models()
        except Exception:
            models = {}

    st.markdown(
        _compact_html(
            """
            <div class="ds-compact-header">
                <h1 class="ds-page-title">Conservation Advisory</h1>
                <p class="ds-page-subtitle">Plain-language, station-specific water planning advice combining historical well measurements, satellite land/soil estimates, and model forecasts.</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    render_ai_station_advisory_section(df, models=models)