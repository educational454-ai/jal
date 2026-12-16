"""Refined Groundwater Explorer GIS workbench for BhujalDrishti."""
from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from components.icons import svg_icon
from components.map_view import (
    load_purandar_boundary_geojson,
    render_groundwater_map,
    validate_station_coordinates,
)
from components.sidebar import navigate_to
from screens.analytics import render_groundwater_analytics_section
from services.data_loader import get_depth_tier, get_depth_tier_category
from services.spatial_idw import (
    IDW_METHODOLOGY_NOTE,
    build_date_station_snapshot,
    compute_coverage_summary,
    compute_idw_surface,
    list_observation_dates,
    select_default_observation_date,
)
from styles.theme import get_current_theme

_TIER_ACCENT = {
    "Shallow": "#13877F",
    "Moderate": "#D9A044",
    "Deep": "#D75C5C",
    "Unknown": "#64748B",
}

_BASEMAP_OPTIONS = {
    "Street (OpenStreetMap)": "street",
    "Terrain (OpenTopoMap SRTM)": "terrain",
    "Satellite (Esri Imagery)": "satellite",
    "Minimal (CARTO)": "minimal",
}

_DEPTH_FILTER_OPTIONS = [
    "All Depth Categories",
    "Shallow (< 4 m MBGL)",
    "Moderate (4–8 m MBGL)",
    "Deep (> 8 m MBGL)",
]

_DEPTH_FILTER_MAP = {
    "Shallow (< 4 m MBGL)": "Shallow",
    "Moderate (4–8 m MBGL)": "Moderate",
    "Deep (> 8 m MBGL)": "Deep",
}


def compute_observation_scope(
    df: pd.DataFrame,
    mode: str = "Latest available per station",
    survey_year: int | None = None,
    survey_season: str = "All Seasons in Year",
) -> pd.DataFrame:
    """Compute per-station monitoring snapshots for either Latest Available mode or Historical Period mode.

    In Historical Period mode, returns ONLY actual observations recorded inside the selected period
    without carrying older observations forward or interpolating missing measurements.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df_sorted = df.sort_values(["station", "date"]).copy()
    df_sorted["date"] = pd.to_datetime(df_sorted["date"])
    df_sorted["prev_date"] = df_sorted.groupby("station")["date"].shift(1)
    df_sorted["prev_gw_level_mbgl"] = df_sorted.groupby("station")["gw_level_mbgl"].shift(1)
    df_sorted["total_station_records"] = df_sorted.groupby("station")["date"].transform("count")
    df_sorted["depth_change_m"] = df_sorted["gw_level_mbgl"] - df_sorted["prev_gw_level_mbgl"]
    df_sorted["days_elapsed"] = (df_sorted["date"] - df_sorted["prev_date"]).dt.days

    if mode == "Historical survey period":
        scoped = df_sorted.copy()
        if survey_year is not None:
            scoped = scoped[scoped["year"] == int(survey_year)]
        if survey_season and survey_season != "All Seasons in Year":
            scoped = scoped[scoped["season_tag"] == survey_season]
        if scoped.empty:
            return scoped
        return scoped.sort_values(["station", "date"]).groupby("station", as_index=False).last()

    return df_sorted.groupby("station", as_index=False).last()


def filter_explorer_stations(
    scope_df: pd.DataFrame,
    depth_category: str = "All Depth Categories",
    station_search: str = "All Stations",
    grid_filter: str = "All Stations",
    recency_filter: str = "All Records",
) -> pd.DataFrame:
    """Filter scoped station snapshots by depth category, station search, grid status, and recency."""
    if scope_df is None or scope_df.empty:
        return pd.DataFrame() if scope_df is None else scope_df.copy()

    out = scope_df.copy()
    target_cat = _DEPTH_FILTER_MAP.get(depth_category)
    if target_cat:
        out = out[out["gw_level_mbgl"].apply(get_depth_tier_category) == target_cat]
    if grid_filter == "Within 4-Point IMD Grid":
        out = out[out["is_rainfall_extrapolated"].astype(int) == 0]
    elif grid_filter == "Grid-Extrapolated":
        out = out[out["is_rainfall_extrapolated"].astype(int) == 1]
    if recency_filter == "2023 Survey Cycle":
        out = out[pd.to_datetime(out["date"]).dt.year >= 2023]
    elif recency_filter == "Older Records (< 2023)":
        out = out[pd.to_datetime(out["date"]).dt.year < 2023]
    if station_search and station_search != "All Stations":
        out = out[out["station"] == station_search]
    return out


def compute_network_summary(scope_df: pd.DataFrame) -> dict[str, int]:
    """Compute Total, Shallow, Moderate, and Deep counts from the active station scope."""
    if scope_df is None or scope_df.empty:
        return {"total": 0, "shallow": 0, "moderate": 0, "deep": 0}
    cats = scope_df["gw_level_mbgl"].apply(get_depth_tier_category)
    return {
        "total": int(len(scope_df)),
        "shallow": int((cats == "Shallow").sum()),
        "moderate": int((cats == "Moderate").sum()),
        "deep": int((cats == "Deep").sum()),
    }


def _render_station_inspection_panel(
    filtered_stations: pd.DataFrame,
    selected_station_option: str,
    full_df: pd.DataFrame,
    selected_date_label: str = "",
) -> None:
    """Render the right-column Station Inspection Panel for active or unavailable stations."""
    if (
        selected_station_option != "All Stations"
        and not filtered_stations.empty
        and (filtered_stations["station"] == selected_station_option).any()
    ):
        row = filtered_stations[filtered_stations["station"] == selected_station_option].iloc[0]
        st_name = str(row["station"])
        has_active_col = "is_active" in row.index
        is_active = bool(row["is_active"]) if has_active_col else pd.notnull(row.get("gw_level_mbgl"))
        is_active = bool(is_active and pd.notnull(row.get("gw_level_mbgl")))

        if not is_active:
            lat_str = f"{row['latitude']:.4f}°N" if pd.notnull(row.get("latitude")) else "Unrecorded"
            lon_str = f"{row['longitude']:.4f}°E" if pd.notnull(row.get("longitude")) else "Unrecorded"
            obs_date_str = selected_date_label or "—"
            total_obs = int((full_df["station"] == st_name).sum())
            is_eligible = total_obs >= 10
            eligibility_txt = f"Eligible ({total_obs} obs)" if is_eligible else f"Ineligible ({total_obs} < 10 obs)"
            st.markdown(
                f"""
                <div class="inspection-panel" style="border-top: 4px solid #8E9EA4;">
                    <div class="inspection-eyebrow-row">
                        <span class="inspection-eyebrow">Station Inspection</span>
                        <span class="recency-pill-older">Unavailable</span>
                    </div>
                    <h2 class="inspection-station-name">{html.escape(st_name)}</h2>
                    <div class="inspection-coords">{lat_str}, {lon_str}</div>
                    <div class="inspection-depth-hero">
                        <div class="inspection-depth-value" style="color: #8E9EA4;">— <span>m bgl</span></div>
                        <div class="inspection-tier-pill" style="color: #64748B; border-color: #8E9EA455; background: rgba(142,158,164,0.14);">
                            Excluded from IDW
                        </div>
                    </div>
                    <div class="inspection-obs-date">Selected Date: <b>{html.escape(obs_date_str)}</b></div>
                    <div class="inspection-meta-grid">
                        <div class="inspection-meta-item">
                            <span class="inspection-meta-lbl">Data Availability Status</span>
                            <span class="inspection-meta-val">No observation available for the selected date.</span>
                        </div>
                        <div class="inspection-meta-item">
                            <span class="inspection-meta-lbl">Archive Records</span>
                            <span class="inspection-meta-val">{total_obs} historical soundings · {html.escape(eligibility_txt)}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("View Historical Trends", icon=":material/analytics:", type="secondary", use_container_width=True, key="inspect_btn_trends_unavail"):
                st.session_state["explorer_analytics_stations"] = [st_name]
                st.session_state["analytics_sync_pending"] = True
                st.rerun()
            if st.button("View Forecast", icon=":material/timeline:", type="primary", disabled=not is_eligible, use_container_width=True, key="inspect_btn_forecast_unavail"):
                st.session_state["shared_selected_station"] = st_name
                st.session_state["forecast_station_select"] = st_name
                navigate_to("Forecast")
            if st.button("Explore Conservation Advisory", icon=":material/eco:", type="secondary", use_container_width=True, key="inspect_btn_advisory_unavail"):
                st.session_state["shared_selected_station"] = st_name
                st.session_state["ds_ai_station_selector"] = st_name
                st.session_state["ds_selected_station_persist"] = st_name
                navigate_to("Decision Support")
            return

        depth = float(row["gw_level_mbgl"])
        tier_cat = get_depth_tier_category(depth)
        tier_label, _, _ = get_depth_tier(depth)
        accent = _TIER_ACCENT.get(tier_cat, "#64748B")

        obs_dt = pd.to_datetime(row["date"])
        obs_date_str = obs_dt.strftime("%d %b %Y")
        obs_year = int(obs_dt.year)
        is_recent = obs_year >= 2023
        recency_label = "2023 Cycle" if is_recent else f"Historical ({obs_year})"
        recency_cls = "recency-pill-recent" if is_recent else "recency-pill-older"

        lat_str = f"{row['latitude']:.4f}°N" if pd.notnull(row.get("latitude")) else "Unrecorded"
        lon_str = f"{row['longitude']:.4f}°E" if pd.notnull(row.get("longitude")) else "Unrecorded"

        prev_depth = row.get("prev_gw_level_mbgl")
        prev_date = row.get("prev_date")
        prev_str = (
            f"{float(prev_depth):.2f} m ({pd.to_datetime(prev_date).strftime('%d %b %Y')})"
            if pd.notnull(prev_depth) and pd.notnull(prev_date)
            else "No prior observation"
        )

        change = row.get("depth_change_m")
        days = row.get("days_elapsed")
        if pd.isna(change):
            change_str = "—"
            elapsed_str = "Single / baseline record"
        else:
            direction = "Deeper" if change > 0 else ("Shallower" if change < 0 else "Unchanged")
            change_str = f"{change:+.2f} m ({direction})"
            if pd.isna(days):
                elapsed_str = "—"
            else:
                d_int = int(days)
                if d_int >= 2000:
                    elapsed_str = f"{d_int:,} days (6.0-yr gap)"
                elif d_int > 365:
                    elapsed_str = f"{d_int} days ({d_int / 365.25:.1f}-yr gap)"
                else:
                    elapsed_str = f"{d_int} days"

        rain90 = f"{float(row['rain_90d']):.1f} mm" if pd.notnull(row.get("rain_90d")) else "N/A"
        rain365 = f"{float(row['rain_365d']):.1f} mm" if pd.notnull(row.get("rain_365d")) else "N/A"
        extrap_tag = "Extrapolated (outside 4-pt grid)" if bool(row.get("is_rainfall_extrapolated", 0)) else "Within 4-pt IMD grid"

        total_obs = int((full_df["station"] == st_name).sum())
        is_eligible = total_obs >= 10
        eligibility_txt = f"Eligible ({total_obs} obs)" if is_eligible else f"Ineligible ({total_obs} < 10 obs)"

        st.markdown(
            f"""
            <div class="inspection-panel" style="border-top: 4px solid {accent};">
                <div class="inspection-eyebrow-row">
                    <span class="inspection-eyebrow">Station Inspection</span>
                    <span class="{recency_cls}">{html.escape(recency_label)}</span>
                </div>
                <h2 class="inspection-station-name">{html.escape(st_name)}</h2>
                <div class="inspection-coords">{lat_str}, {lon_str} · {html.escape(str(row.get('season_tag', '')))}</div>
                <div class="inspection-depth-hero">
                    <div class="inspection-depth-value" style="color: {accent};">{depth:.2f} <span>m bgl</span></div>
                    <div class="inspection-tier-pill" style="color: {accent}; border-color: {accent}44; background: {accent}14;">
                        {html.escape(tier_label)}
                    </div>
                </div>
                <div class="inspection-obs-date">Observed <b>{obs_date_str}</b> · Contributes to IDW</div>
                <div class="inspection-meta-grid">
                    <div class="inspection-meta-item">
                        <span class="inspection-meta-lbl">Previous Observation</span>
                        <span class="inspection-meta-val">{html.escape(prev_str)}</span>
                    </div>
                    <div class="inspection-meta-item">
                        <span class="inspection-meta-lbl">Observed Change &amp; Interval</span>
                        <span class="inspection-meta-val">{html.escape(change_str)} · {html.escape(elapsed_str)}</span>
                    </div>
                    <div class="inspection-meta-item">
                        <span class="inspection-meta-lbl">90d / 365d Antecedent Rain</span>
                        <span class="inspection-meta-val">{rain90} · {rain365}</span>
                        <span class="inspection-meta-sub">{html.escape(extrap_tag)}</span>
                    </div>
                    <div class="inspection-meta-item">
                        <span class="inspection-meta-lbl">Forecast Status</span>
                        <span class="inspection-meta-val">{html.escape(eligibility_txt)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "View Historical Trends",
            icon=":material/analytics:",
            type="secondary",
            use_container_width=True,
            key="inspect_btn_trends",
        ):
            st.session_state["explorer_analytics_stations"] = [st_name]
            st.session_state["analytics_sync_pending"] = True
            st.toast(f"Selected {st_name} in Historical Trends below.")
            st.rerun()

        if st.button(
            "View Forecast",
            icon=":material/timeline:",
            type="primary",
            disabled=not is_eligible,
            use_container_width=True,
            key="inspect_btn_forecast",
        ):
            st.session_state["shared_selected_station"] = st_name
            st.session_state["forecast_station_select"] = st_name
            navigate_to("Forecast")

        if not is_eligible:
            st.caption(f"Forecast disabled: requires at least 10 records ({total_obs} recorded).")

        if st.button(
            "Explore Conservation Advisory",
            icon=":material/eco:",
            type="secondary",
            use_container_width=True,
            key="inspect_btn_advisory",
        ):
            st.session_state["shared_selected_station"] = st_name
            st.session_state["ds_ai_station_selector"] = st_name
            st.session_state["ds_selected_station_persist"] = st_name
            navigate_to("Decision Support")
    else:
        pin_svg = svg_icon("map-pin", size=24, cls="ui-icon ui-icon-accent")
        if filtered_stations.empty:
            st.markdown(
                f"""
                <div class="inspection-panel inspection-empty-state">
                    <div class="inspection-empty-icon">{pin_svg}</div>
                    <h2 class="inspection-empty-title">No matching stations</h2>
                    <p class="inspection-empty-desc">
                        Reset active filters or choose another survey period to restore station markers.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="inspection-panel inspection-empty-state">
                    <div class="inspection-empty-icon">{pin_svg}</div>
                    <h2 class="inspection-empty-title">Select a monitoring station</h2>
                    <p class="inspection-empty-desc">
                        Click a station marker on the map or pick a well above to inspect depth records and forecast eligibility.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _reset_explorer_filters(default_date_iso: str | None = None) -> None:
    """Callback to reset all toolbar filters cleanly before widget instantiation."""
    if default_date_iso:
        st.session_state["map_selected_date_iso"] = default_date_iso
    st.session_state["map_depth_filter_select"] = "All Depth Categories"
    st.session_state["map_station_search_select"] = "All Stations"
    st.session_state["map_basemap_select"] = "Street (OpenStreetMap)"
    st.session_state["map_show_boundary"] = True
    st.session_state["map_show_idw"] = True
    st.session_state["map_reset_seq"] = int(st.session_state.get("map_reset_seq", 0)) + 1


def render_groundwater_map_screen(df: pd.DataFrame) -> None:
    """Render the temporally consistent Groundwater Explorer GIS workbench with same-date IDW (p=2)."""
    active_theme = get_current_theme()

    date_records = list_observation_dates(df)
    if not date_records:
        st.warning("No valid monitoring observation dates found in the dataset.")
        return

    default_date_iso = select_default_observation_date(date_records)
    date_iso_list = [r["date_iso"] for r in date_records]
    date_display_map = {r["date_iso"]: r["display_label"] for r in date_records}

    pending_st = st.session_state.pop("_pending_map_station", None)
    if pending_st:
        st.session_state["map_station_search_select"] = pending_st
        if pending_st != "All Stations":
            st.session_state["shared_selected_station"] = pending_st
    elif st.session_state.get("_screen_changed_on_render"):
        shared_st = st.session_state.get("shared_selected_station")
        if shared_st:
            st.session_state["map_station_search_select"] = shared_st

    if st.session_state.get("map_selected_date_iso") not in date_iso_list:
        st.session_state["map_selected_date_iso"] = default_date_iso
    st.session_state.setdefault("map_depth_filter_select", "All Depth Categories")
    st.session_state.setdefault("map_station_search_select", "All Stations")
    st.session_state.setdefault("map_basemap_select", "Street (OpenStreetMap)")
    st.session_state.setdefault("map_show_boundary", True)
    st.session_state.setdefault("map_show_idw", True)
    st.session_state.setdefault("map_reset_seq", 0)

    # 1. Compact Header
    year_min = int(df["year"].min())
    year_max = int(df["year"].max())
    n_rounds = len(date_records)
    st.markdown(
        f"""
        <div class="explorer-compact-header">
            <div class="explorer-header-left">
                <h1 class="explorer-page-title">Groundwater Explorer</h1>
                <p class="explorer-page-subtitle">Temporally consistent groundwater depth snapshot and exploratory same-date IDW (p = 2) across Purandar, Maharashtra.</p>
            </div>
            <div class="explorer-archive-pill">Single-Date Spatial Snapshot · {year_min}–{year_max} ({n_rounds} dates)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Single-Row Toolbar (Observation Date | Station | Depth Category | Layers | Reset)
    c_date, c_station, c_depth, c_layers, c_reset = st.columns(
        [1.55, 1.15, 1.12, 0.72, 0.72], gap="small"
    )

    with c_date:
        selected_date_iso = st.selectbox(
            "Observation Date",
            options=date_iso_list,
            format_func=lambda iso: date_display_map.get(iso, iso),
            key="map_selected_date_iso",
            filter_mode=None,
            help="Select a single survey date. All IDW calculations use only stations measured on this exact date.",
        )

    snapshot_df = build_date_station_snapshot(df, selected_date_iso)
    cov_summary = compute_coverage_summary(snapshot_df, selected_date_iso)
    selected_date_label = cov_summary["selected_date_label"]

    with c_station:
        station_options = ["All Stations"] + (
            sorted(snapshot_df["station"].unique().tolist()) if not snapshot_df.empty else []
        )
        if st.session_state.get("map_station_search_select") not in station_options:
            st.session_state["map_station_search_select"] = "All Stations"
        selected_station_option = st.selectbox(
            "Station",
            options=station_options,
            key="map_station_search_select",
            filter_mode=None,
        )
        if selected_station_option != "All Stations":
            st.session_state["shared_selected_station"] = selected_station_option

    with c_depth:
        selected_depth_cat = st.selectbox(
            "Depth Category",
            options=_DEPTH_FILTER_OPTIONS,
            key="map_depth_filter_select",
            filter_mode=None,
        )

    with c_layers:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        with st.popover("Layers", use_container_width=True):
            basemap_label = st.selectbox(
                "Basemap",
                options=list(_BASEMAP_OPTIONS.keys()),
                key="map_basemap_select",
                filter_mode=None,
            )
            basemap_key = _BASEMAP_OPTIONS.get(basemap_label, "street")
            show_idw = st.checkbox(
                "Exploratory IDW Surface (p = 2)",
                key="map_show_idw",
                help="Interpolates active observations on the selected date only, clipped to station convex hull and Purandar boundary.",
            )
            show_boundary = st.checkbox(
                "Purandar Taluka Boundary (ODbL 1.0)",
                key="map_show_boundary",
                help="Official Purandar Taluka ADM3 polygon (Local Government Directory / geoBoundaries, EPSG:4326).",
            )

    with c_reset:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            use_container_width=True,
            key="map_reset_filters_btn",
            on_click=_reset_explorer_filters,
            args=(default_date_iso,),
        )

    active_all_df = snapshot_df[snapshot_df["is_active"]].copy()
    target_tier_cat = _DEPTH_FILTER_MAP.get(selected_depth_cat)
    if target_tier_cat:
        map_stations_df = snapshot_df[
            (~snapshot_df["is_active"])
            | (snapshot_df["gw_level_mbgl"].apply(get_depth_tier_category) == target_tier_cat)
        ].copy()
        active_for_idw = active_all_df[
            active_all_df["gw_level_mbgl"].apply(get_depth_tier_category) == target_tier_cat
        ].copy()
    else:
        map_stations_df = snapshot_df.copy()
        active_for_idw = active_all_df.copy()

    map_stations_df, invalid_coords = validate_station_coordinates(map_stations_df)
    if len(invalid_coords) > 0:
        bad_names = ", ".join(invalid_coords["station"].astype(str).tolist())
        st.warning(
            f"Excluded {len(invalid_coords)} record(s) with missing or out-of-region coordinates from map rendering: {bad_names}."
        )

    # 3. Six Compact Data Coverage & Transparency Cards Above Map
    min_d_str = f"{cov_summary['min_depth_m']:.2f} m" if cov_summary["min_depth_m"] is not None else "—"
    max_d_str = f"{cov_summary['max_depth_m']:.2f} m" if cov_summary["max_depth_m"] is not None else "—"
    accent_main = "#123D46" if active_theme == "light" else "#58B9E8"
    cov_cards = [
        ("Selected Date", selected_date_label, accent_main),
        ("Total Stations", f"{cov_summary['total_stations']}", accent_main),
        ("Contributing Stations", f"{cov_summary['contributing_stations']}", "#13877F"),
        ("Station Coverage", f"{cov_summary['coverage_pct']:.2f}%", "#13877F"),
        ("Minimum Depth", min_d_str, "#D9A044"),
        ("Maximum Depth", max_d_str, "#D75C5C"),
    ]
    cards_html = "".join(
        f'<div class="explorer-cov-card" style="border-top: 3px solid {b_hex};">'
        f'<span class="explorer-cov-lbl">{html.escape(lbl)}</span>'
        f'<span class="explorer-cov-val">{html.escape(val)}</span>'
        f"</div>"
        for lbl, val, b_hex in cov_cards
    )
    st.markdown(f'<div class="explorer-coverage-grid">{cards_html}</div>', unsafe_allow_html=True)

    # Compute IDW surface strictly on same-date active stations
    boundary_gj = load_purandar_boundary_geojson() if show_boundary else None
    idw_result = (
        compute_idw_surface(
            active_for_idw,
            boundary_geojson=boundary_gj,
            clip_to_boundary=bool(show_boundary),
            power=2.0,
        )
        if show_idw
        else {"available": False, "reason": "Exploratory IDW surface layer toggled off by user."}
    )

    # 4. Main Two-Column GIS Workspace (75% Interactive Map / 25% Station Inspection Panel)
    col_map, col_panel = st.columns([3.0, 1.0], gap="medium")

    with col_map:
        tier_inline_txt = (
            f"Shallow (< 4 m): {cov_summary['shallow']} · "
            f"Moderate (4–8 m): {cov_summary['moderate']} · "
            f"Deep (> 8 m): {cov_summary['deep']}"
        )
        st.markdown(
            f"""
            <div class="explorer-map-title-row">
                <h3 class="explorer-map-title">Groundwater Depth Distribution — {html.escape(selected_date_label)}</h3>
                <span class="explorer-tier-inline">{html.escape(tier_inline_txt)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_idw and not idw_result.get("available"):
            st.info(
                f"Interpolated IDW surface omitted for {selected_date_label}: {idw_result.get('reason', 'Insufficient spatial coverage.')} Displaying station markers only."
            )

        filter_sig = f"date|{selected_date_iso}|{selected_depth_cat}"
        selected_for_map = None if selected_station_option == "All Stations" else selected_station_option
        map_event = render_groundwater_map(
            filtered_stations=map_stations_df,
            selected_station=selected_for_map,
            theme=active_theme,
            basemap=basemap_key,
            show_boundary=show_boundary,
            reset_seq=int(st.session_state.get("map_reset_seq", 0)),
            filter_sig=filter_sig,
            idw_overlay=idw_result,
            selected_date_label=selected_date_label,
        )
        st.markdown(
            f'<div class="explorer-methodology-note">{html.escape(IDW_METHODOLOGY_NOTE)}</div>',
            unsafe_allow_html=True,
        )

        if isinstance(map_event, dict) and map_event.get("station"):
            clicked_st = map_event["station"]
            click_ts = map_event.get("ts")
            if click_ts != st.session_state.get("last_map_click_ts") and clicked_st in station_options:
                st.session_state["last_map_click_ts"] = click_ts
                st.session_state["_pending_map_station"] = clicked_st
                st.rerun()

    with col_panel:
        _render_station_inspection_panel(
            filtered_stations=snapshot_df,
            selected_station_option=selected_station_option,
            full_df=df,
            selected_date_label=selected_date_label,
        )

    # 5. Concise Expandable Scientific & Spatial Limitations ("Understanding this map")
    with st.expander("Understanding this map", expanded=False):
        st.markdown(
            """
            - **Temporal Consistency:** Every spatial map snapshot and IDW (p = 2) surface restricts inputs strictly to monitoring stations actually measured on the **single selected date**—older station records from prior years are displayed in grey and never combined or carried forward into the surface.
            - **Spatial Generalization & Hull Clipping:** Leave-One-Station-Out validation confirmed near-zero out-of-sample spatial generalization (`LOSO-CV R² ≈ 0.022`) across sparse wells in heterogeneous Deccan basalt. Any IDW surface is clipped to the convex hull of active monitoring points (and Purandar Taluka boundary where enabled) and represents an exploratory visual estimate rather than an exact continuous aquifer model.
            - **MBGL Interpretation:** Depth is measured in **Metres Below Ground Level (m bgl)**—higher values indicate water lying deeper below the ground surface. Depth magnitude alone does not classify a well as depleted, critical, or unsafe.
            - **Project-Defined Depth Categories:** Shallow (`< 4 m`), Moderate (`4–8 m`), and Deep (`> 8 m MBGL`) are project visual reference bands, **not** official CGWB groundwater exploitation categories.
            - **Data & Geographical Layer Sources:** Well soundings from CGWB; gridded rainfall lookbacks from IMD (`0.25° × 0.25°`); Purandar Taluka ADM3 polygon (`EPSG:4326`, `~1,098.8 km²`, 11/11 wells verified inside boundary, `does not establish sub-parcel positional accuracy`) from Local Government Directory (`lgdirectory.gov.in`) via geoBoundaries (`ODbL 1.0`). Basemaps: OpenStreetMap, OpenTopoMap (SRTM contours), Esri World Imagery, and CARTO.
            """
        )

    # 6. Dedicated Groundwater Analytics Section (4 Plotly & Table Tabs)
    focused_st = None if selected_station_option == "All Stations" else selected_station_option
    filtered_names = (
        sorted(active_for_idw["station"].unique().tolist())
        if target_tier_cat
        else None
    )
    render_groundwater_analytics_section(
        df,
        theme=active_theme,
        focused_station=focused_st,
        filtered_station_names=filtered_names,
    )
