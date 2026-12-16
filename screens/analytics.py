"""Interactive Groundwater Analytics section relocated into Groundwater Explorer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    render_plotly_annual_rainfall,
    render_plotly_historical_trends,
    render_plotly_rainfall_groundwater,
    render_plotly_seasonal_recovery,
)
from components.metric_cards import render_kpi_card
from services.data_loader import (
    get_depth_tier,
    get_depth_tier_category,
    get_latest_per_station,
    get_rainfall_groundwater_correlations,
    get_seasonal_matched_comparison,
)


def _prepare_station_records_df(
    df: pd.DataFrame,
    scope_mode: str = "Latest observation per station",
    station_filter: list[str] | None = None,
    depth_filter: str = "All",
    search_query: str = "",
) -> pd.DataFrame:
    """Build filterable, sortable station records DataFrame with previous observation and intervals."""
    work = df.sort_values(["station", "date"]).copy()
    work["date"] = pd.to_datetime(work["date"])
    work["prev_date"] = work.groupby("station")["date"].shift(1)
    work["prev_gw_level_mbgl"] = work.groupby("station")["gw_level_mbgl"].shift(1)
    work["depth_change_m"] = work["gw_level_mbgl"] - work["prev_gw_level_mbgl"]
    work["days_elapsed"] = (work["date"] - work["prev_date"]).dt.days

    if scope_mode == "Latest observation per station":
        work = work.groupby("station", as_index=False).last()
    else:
        work = work.sort_values(["date", "station"], ascending=[False, True])

    if station_filter:
        work = work[work["station"].isin(station_filter)]

    work["category"] = work["gw_level_mbgl"].apply(get_depth_tier_category)
    if depth_filter != "All":
        work = work[work["category"] == depth_filter]

    if search_query.strip():
        q = search_query.strip().lower()
        work = work[
            work["station"].str.lower().str.contains(q, na=False)
            | work["season_tag"].astype(str).str.lower().str.contains(q, na=False)
            | work["date"].dt.strftime("%d-%b-%Y").str.lower().str.contains(q, na=False)
        ]

    if work.empty:
        return pd.DataFrame(
            columns=[
                "Station Name",
                "Observation Date",
                "Groundwater Depth (m MBGL)",
                "Depth Category",
                "Previous Observation",
                "Observed Change",
                "Elapsed Days",
                "90d Rain (mm)",
                "365d Rain (mm)",
            ]
        )

    def _fmt_prev(row: pd.Series) -> str:
        pd_val = row.get("prev_gw_level_mbgl")
        pd_dt = row.get("prev_date")
        if pd.isna(pd_val) or pd.isna(pd_dt):
            return "—"
        return f"{pd_val:.2f} m ({pd.to_datetime(pd_dt).strftime('%d-%b-%Y')})"

    def _fmt_change(row: pd.Series) -> str:
        diff = row.get("depth_change_m")
        if pd.isna(diff):
            return "—"
        tag = " (6.0-yr gap)" if (row.get("days_elapsed") or 0) >= 2000 else ""
        if diff > 0:
            return f"+{diff:.2f} m (Deeper){tag}"
        if diff < 0:
            return f"{diff:.2f} m (Shallower){tag}"
        return f"0.00 m (Unchanged){tag}"

    def _fmt_days(row: pd.Series) -> str:
        d = row.get("days_elapsed")
        if pd.isna(d):
            return "—"
        d_int = int(d)
        if d_int >= 2000:
            return f"{d_int:,} days (6.0-yr gap)"
        if d_int > 365:
            return f"{d_int} days ({d_int / 365.25:.1f}-yr gap)"
        return f"{d_int} days"

    out = pd.DataFrame(
        {
            "Station Name": work["station"].values,
            "Observation Date": work["date"].dt.strftime("%Y-%m-%d").values,
            "Groundwater Depth (m MBGL)": work["gw_level_mbgl"].round(2).values,
            "Depth Category": work["gw_level_mbgl"].apply(lambda x: get_depth_tier(x)[0]).values,
            "Previous Observation": work.apply(_fmt_prev, axis=1).values,
            "Observed Change": work.apply(_fmt_change, axis=1).values,
            "Elapsed Days": work.apply(_fmt_days, axis=1).values,
            "90d Rain (mm)": work["rain_90d"].round(1).values if "rain_90d" in work.columns else None,
            "365d Rain (mm)": work["rain_365d"].round(1).values if "rain_365d" in work.columns else None,
        }
    )
    return out.reset_index(drop=True)


def render_groundwater_analytics_section(
    df: pd.DataFrame,
    theme: str = "light",
    focused_station: str | None = None,
    filtered_station_names: list[str] | None = None,
) -> None:
    """Render the dedicated 4-tab Groundwater Analytics workbench below the GIS workspace."""
    all_stations = sorted(df["station"].dropna().unique().tolist())

    st.markdown('<div id="groundwater-analytics" class="analytics-section-divider"></div>', unsafe_allow_html=True)
    st.markdown("## Groundwater Analytics")
    st.caption(
        "Interactive historical trajectories, matched seasonal recovery, antecedent rainfall analysis, "
        "and downloadable station monitoring records (1996–2023)."
    )

    tab_trends, tab_seasonal, tab_rainfall, tab_records = st.tabs([
        "Historical Trends",
        "Seasonal Recovery",
        "Rainfall Analysis",
        "Station Records",
    ])

    # Tab 1: Historical Trends
    with tab_trends:
        if (
            "explorer_analytics_stations" not in st.session_state
            or not isinstance(st.session_state["explorer_analytics_stations"], list)
        ):
            st.session_state["explorer_analytics_stations"] = (
                [focused_station] if focused_station and focused_station in all_stations else []
            )
        elif focused_station and focused_station in all_stations and st.session_state.get("analytics_sync_pending"):
            st.session_state["explorer_analytics_stations"] = [focused_station]
            st.session_state["analytics_sync_pending"] = False

        y_min = int(df["year"].min())
        y_max = int(df["year"].max())
        c_multi, c_yr, c_opt1, c_opt2 = st.columns([1.65, 1.15, 0.85, 0.95])
        with c_multi:
            selected_compare = st.multiselect(
                "Compare Monitoring Stations",
                options=all_stations,
                key="explorer_analytics_stations",
                help="Overlay individual monitoring wells alongside the regional survey mean.",
            )
        with c_yr:
            yr_range = st.slider(
                "Observation Year Range",
                min_value=y_min,
                max_value=y_max,
                value=(y_min, y_max),
                key="analytics_year_range",
            )
        with c_opt1:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            show_mean = st.checkbox("Regional Mean", value=True, key="analytics_show_mean")
        with c_opt2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            show_range = st.checkbox("Min–Max Spread", value=True, key="analytics_show_range")

        trend_df = df if not filtered_station_names else df[df["station"].isin(filtered_station_names)]
        trend_df = trend_df[(trend_df["year"] >= yr_range[0]) & (trend_df["year"] <= yr_range[1])]
        if trend_df.empty:
            st.info("No monitoring observations fall within the active filters and year range.")
        else:
            render_plotly_historical_trends(
                trend_df,
                selected_stations=selected_compare,
                show_regional_mean=show_mean,
                show_regional_range=show_range,
                theme=theme,
            )
            st.caption(
                "*Discrete CGWB soundings only (no interpolated intermediate values); reporting station counts vary by survey date. Use chart modebar to zoom, reset view, or export PNG.*"
            )

    # Tab 2: Seasonal Recovery
    with tab_seasonal:
        seasonal_df = df if not filtered_station_names else df[df["station"].isin(filtered_station_names)]
        render_seasonal_analysis_content(seasonal_df, theme=theme)

    # Tab 3: Rainfall Analysis
    with tab_rainfall:
        rain_df = df if not filtered_station_names else df[df["station"].isin(filtered_station_names)]
        render_rainfall_relationship_content(rain_df, theme=theme)

    # Tab 4: Station Records
    with tab_records:
        c_scope, c_st, c_cat, c_search = st.columns([1.25, 1.35, 0.95, 1.25])
        with c_scope:
            rec_scope = st.selectbox(
                "Record Scope",
                options=["Latest observation per station", "Full historical record"],
                index=0 if not focused_station else 1,
                key="records_scope_mode",
            )
        with c_st:
            default_st = [focused_station] if focused_station and focused_station in all_stations else []
            rec_stations = st.multiselect(
                "Filter Stations",
                options=all_stations,
                default=default_st,
                key="records_station_filter",
                placeholder="All stations",
            )
        with c_cat:
            rec_depth = st.selectbox(
                "Depth Category",
                options=["All", "Shallow", "Moderate", "Deep"],
                index=0,
                key="records_depth_filter",
            )
        with c_search:
            rec_search = st.text_input(
                "Search Records",
                value="",
                key="records_search_input",
                placeholder="Station, date, season...",
            )

        table_df = _prepare_station_records_df(
            df,
            scope_mode=rec_scope,
            station_filter=rec_stations or None,
            depth_filter=rec_depth,
            search_query=rec_search,
        )

        if table_df.empty:
            st.info("No historical records match your current Station Records filters.")
        else:
            st.dataframe(
                table_df,
                use_container_width=True,
                hide_index=True,
                height=min(460, int((len(table_df) + 1) * 35.5 + 12)),
            )
            c_dl, c_note = st.columns([1.0, 2.5])
            with c_dl:
                st.download_button(
                    label="Download Filtered CSV",
                    data=table_df.to_csv(index=False).encode("utf-8"),
                    file_name="purandar_groundwater_records.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    use_container_width=True,
                    key="records_csv_download",
                )
            with c_note:
                st.caption(
                    f"Showing **{len(table_df):,}** historical monitoring record(s). "
                    "Column headers are sortable; multi-year observation gaps (such as Zendewadi's 6.0-year gap) are flagged inline."
                )


def render_seasonal_analysis_content(df: pd.DataFrame, theme: str = "light") -> None:
    """Render Seasonal Recovery analysis using strictly matched May vs November station-year pairs."""
    st.markdown("#### Seasonal Groundwater Recharge: Pre-Monsoon (May) vs. Post-Monsoon (Nov)")
    st.caption(
        "Comparing pre-monsoon summer lows (May) to post-monsoon depths (November) for the exact same "
        "station and calendar year across the historical record."
    )

    seasonal_data = get_seasonal_matched_comparison(df)
    if not seasonal_data["has_data"] or seasonal_data["count"] < 2:
        st.info("Insufficient matched May and November observations in the current filter scope to compute paired statistics.")
        return

    count = seasonal_data["count"]
    y_min = seasonal_data["year_min"]
    y_max = seasonal_data["year_max"]
    mean_diff = seasonal_data["mean_change_m"]
    median_rise = seasonal_data["median_rise_m"]
    n_years = seasonal_data["yearly_summary"]["year"].nunique()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            label="Matched Station-Years",
            value=f"{count} Pairs",
            caption="Same-station May & Nov observations in the same calendar year.",
        )
    with k2:
        render_kpi_card(
            label="Matched Year Span",
            value=f"{y_min}–{y_max}",
            caption=f"{n_years} distinct years with paired seasonal soundings.",
        )
    with k3:
        render_kpi_card(
            label="Mean Change (Nov − May)",
            value=f"{mean_diff:+.2f} m",
            caption="Negative values indicate shallower water levels post-monsoon.",
        )
    with k4:
        render_kpi_card(
            label="Median Seasonal Rise",
            value=f"+{median_rise:.2f} m",
            caption="Median May-to-November elevation gain across matched pairs.",
        )

    render_plotly_seasonal_recovery(seasonal_data["yearly_summary"], theme=theme)
    st.caption(
        "*Empirical comparison of strictly paired May–Nov observations (not a predictive model). "
        "Observed seasonal recovery reflects the net hydrological balance—monsoon recharge and return flows "
        "minus baseflow discharge, evapotranspiration, and local groundwater extraction—and is not caused exclusively by rainfall.*"
    )


def render_rainfall_relationship_content(df: pd.DataFrame, theme: str = "light") -> None:
    """Render Rainfall & Groundwater relationship and antecedent rainfall history."""
    st.markdown("#### Antecedent Rainfall & Groundwater Depth Analysis")
    st.caption(
        "Explore 30-day, 90-day, 180-day, and 365-day cumulative antecedent rainfall (mm) against "
        "in-situ groundwater depth (m MBGL) across 1996–2023."
    )

    corr_data = get_rainfall_groundwater_correlations(df)
    if not corr_data["has_data"] or corr_data["n_obs"] < 5:
        st.info("Insufficient antecedent rainfall and groundwater observations in the current filter scope.")
        return

    # Compute 30-day stats dynamically alongside 90d/180d/365d from get_rainfall_groundwater_correlations
    windows_stats = dict(corr_data["windows"])
    if "rain_30d" in df.columns:
        clean_30 = df.dropna(subset=["gw_level_mbgl", "rain_30d"])
        if len(clean_30) >= 5:
            p30 = clean_30["gw_level_mbgl"].corr(clean_30["rain_30d"], method="pearson")
            s30 = clean_30["gw_level_mbgl"].corr(clean_30["rain_30d"], method="spearman")
            windows_stats["rain_30d"] = {
                "pearson": float(p30) if pd.notnull(p30) else 0.0,
                "spearman": float(s30) if pd.notnull(s30) else 0.0,
                "mean_mm": float(clean_30["rain_30d"].mean()),
            }

    window_options = {
        "Preceding 365-Day Rainfall (Annual Cycle)": "rain_365d",
        "Preceding 180-Day Rainfall (Multi-Month Recharge)": "rain_180d",
        "Preceding 90-Day Rainfall (Seasonal Monsoon)": "rain_90d",
        "Preceding 30-Day Rainfall (Short-Term Lookback)": "rain_30d",
    }

    c_sel, c_stat = st.columns([1.6, 2.4])
    with c_sel:
        selected_label = st.selectbox(
            "Antecedent Rainfall Window",
            options=list(window_options.keys()),
            index=0,
            key="rain_gw_window_select",
        )
        selected_col = window_options[selected_label]
    with c_stat:
        w_info = windows_stats.get(selected_col, {})
        st.caption(
            f"**Pooled Exploratory Correlation ({corr_data['n_obs']} observations, 1996–2023):**  \n"
            f"Spearman $\\rho = {w_info.get('spearman', 0.0):+.3f}$ · Pearson $r = {w_info.get('pearson', 0.0):+.3f}$ · "
            f"Mean accumulation: **{w_info.get('mean_mm', 0.0):.0f} mm**  \n"
            "*Correlation reflects co-variation only and does not establish causation; infiltration lags vary across fractured basalt wells.*"
        )

    render_plotly_rainfall_groundwater(df, window_col=selected_col, theme=theme)

    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, wk) in zip(
        [c1, c2, c3, c4],
        [
            ("30-Day Lookback", "rain_30d"),
            ("90-Day Lookback", "rain_90d"),
            ("180-Day Lookback", "rain_180d"),
            ("365-Day Lookback", "rain_365d"),
        ],
    ):
        ws = windows_stats.get(wk, {})
        with col:
            render_kpi_card(
                label=lbl,
                value=f"ρ = {ws.get('spearman', 0.0):+.2f}",
                caption=f"r = {ws.get('pearson', 0.0):+.2f} · Mean {ws.get('mean_mm', 0.0):.0f} mm",
            )

    st.markdown("##### Preceding 365-Day Antecedent Rainfall History (1996–2023)")
    render_plotly_annual_rainfall(df, theme=theme)
