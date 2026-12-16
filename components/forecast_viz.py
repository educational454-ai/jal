"""Modular Plotly and SVG scientific visualizations for the Groundwater Forecast page."""
from __future__ import annotations

from pathlib import Path
import html
import numpy as np
import pandas as pd
import streamlit as st

from components.charts import _PLOTLY_CONFIG, _plotly_layout_base
from services.data_loader import get_depth_tier_category
from services.model_service import predict_next_observation
from styles.theme import get_theme_palette

_TIER_COLORS = {
    "Shallow": "#13877F",
    "Moderate": "#D9A044",
    "Deep": "#D75C5C",
    "Unknown": "#64748B",
}

_FEATURE_METADATA = {
    "gwl_current": ("Current Depth (m MBGL)", "Historical groundwater depth"),
    "month_cos": ("Month (Cosine Cycle)", "Seasonal indicators"),
    "month_sin": ("Month (Sine Cycle)", "Seasonal indicators"),
    "quarter_sin": ("Quarter (Sine Cycle)", "Seasonal indicators"),
    "quarter_cos": ("Quarter (Cosine Cycle)", "Seasonal indicators"),
    "potential_evaporation_mm_sum_90d": ("90d Potential Evaporation (ERA5)", "Climate and evaporative demand"),
    "potential_evaporation_mm_sum_365d": ("365d Potential Evaporation (ERA5)", "Climate and evaporative demand"),
    "temperature_c_mean_90d": ("90d Mean Temperature (ERA5)", "Climate and evaporative demand"),
    "temperature_c_mean_365d": ("365d Mean Temperature (ERA5)", "Climate and evaporative demand"),
    "sand_0_30cm_pct": ("Topsoil Sand 0–30 cm (%)", "Soil properties"),
    "sand_30_100cm_pct": ("Subsoil Sand 30–100 cm (%)", "Soil properties"),
    "clay_0_30cm_pct": ("Topsoil Clay 0–30 cm (%)", "Soil properties"),
    "clay_30_100cm_pct": ("Subsoil Clay 30–100 cm (%)", "Soil properties"),
    "bdod_0_30cm_g_cm3": ("Topsoil Bulk Density 0–30 cm", "Soil properties"),
    "bdod_30_100cm_g_cm3": ("Subsoil Bulk Density 30–100 cm", "Soil properties"),
    "cfvo_30_100cm_vol_pct": ("Coarse Fragments 30–100 cm (%)", "Soil properties"),
}


def _compact_html(raw: str) -> str:
    """Strip leading whitespace per line so Streamlit Markdown never renders code blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def compute_sensitivity_curve(
    models: dict,
    latest_record: pd.Series,
    factors: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate actual model predictions across hypothetical PE/moisture adjustment factors."""
    if factors is None:
        factors = list(range(-50, 55, 5))
    rows = []
    for f in factors:
        res = predict_next_observation(models, latest_record, rain_factor=float(f))
        rows.append(
            {
                "factor": int(f),
                "pe_multiplier": 1.0 - (f / 100.0),
                "pred_val": float(res["pred_val"]),
                "lower_b": float(res["lower_b"]),
                "upper_b": float(res["upper_b"]),
            }
        )
    return pd.DataFrame(rows)


def get_grouped_feature_importances(
    gb_model, feature_cols: list[str] | None = None
) -> pd.DataFrame:
    """Extract global feature importance scores grouped by meaningful hydrogeological categories."""
    if gb_model is None or not hasattr(gb_model, "feature_importances_"):
        return pd.DataFrame()
    if feature_cols is None:
        feature_cols = list(getattr(gb_model, "feature_names_in_", []))
    if not feature_cols:
        return pd.DataFrame()
    importances = list(gb_model.feature_importances_)
    if len(importances) != len(feature_cols):
        return pd.DataFrame()

    rows = []
    for col, imp in zip(feature_cols, importances):
        label, group = _FEATURE_METADATA.get(col, (col, "Other"))
        rows.append(
            {
                "feature": col,
                "label": label,
                "category": group,
                "importance": float(imp),
                "importance_pct": float(imp) * 100.0,
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=True).reset_index(drop=True)


@st.cache_data
def load_track_a_evaluation_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Track A test comparisons and Track A validation selection results without mixing Track B."""
    comp_path = Path("reports/v2/primary_model_comparison.csv")
    val_path = Path("reports/v2/selected_ml_validation_results.csv")
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    val_df = pd.read_csv(val_path) if val_path.exists() else pd.DataFrame()

    if not comp_df.empty and "Track" in comp_df.columns:
        comp_df = comp_df[comp_df["Track"] == "A"].copy().reset_index(drop=True)
    if not val_df.empty and "Track" in val_df.columns:
        val_df = val_df[val_df["Track"] == "A"].copy().reset_index(drop=True)
    return comp_df, val_df


@st.cache_data
def load_track_a_test_predictions() -> pd.DataFrame:
    """Load held-out Track A (n=88, 2019–2023) predictions and actual observations."""
    preds_path = Path("reports/v2/uncertainty_aware_predictions.csv")
    if not preds_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(preds_path)
    if "Track" in df.columns:
        df = df[df["Track"] == "A"].copy().reset_index(drop=True)
    if not df.empty:
        df["residual"] = df["Predicted_GWL"] - df["Actual_GWL"]
    return df


def render_depth_comparison_svg(
    observed_mbgl: float,
    predicted_mbgl: float,
    obs_date_str: str,
    theme: str = "light",
) -> None:
    """Render side-by-side conceptual depth comparison SVG on a shared vertical MBGL scale."""
    palette = get_theme_palette(theme)
    is_dark = theme == "dark"

    max_depth = max(14.0, float(observed_mbgl) + 2.5, float(predicted_mbgl) + 2.5)
    min_depth = min(0.0, float(observed_mbgl) - 0.5, float(predicted_mbgl) - 0.5)
    if min_depth < 0:
        min_depth = min(-1.5, min_depth)

    top_pad_y = 66.0
    bottom_y = 296.0
    span_m = max(1.0, max_depth - min_depth)

    def y_for_m(val_m: float) -> float:
        return top_pad_y + ((val_m - min_depth) / span_m) * (bottom_y - top_pad_y)

    surface_y = y_for_m(0.0)
    obs_y = y_for_m(float(observed_mbgl))
    pred_y = y_for_m(float(predicted_mbgl))

    obs_cat = get_depth_tier_category(observed_mbgl)
    pred_cat = get_depth_tier_category(predicted_mbgl)
    obs_col = _TIER_COLORS.get(obs_cat, "#13877F")
    pred_col = _TIER_COLORS.get(pred_cat, "#13877F")

    sky_bg = "#0A1B24" if is_dark else "#EDF4F3"
    unsat_bg = "#28231B" if is_dark else "#F1E8D8"
    sat_obs_bg = "#0E3440" if is_dark else "#CDE7E5"
    sat_pred_bg = "#103A46" if is_dark else "#C6E3E0"
    ground_stroke = "#4D8B6F" if is_dark else "#2E7A56"
    well_wall = "#8BA8B0" if is_dark else "#4A5F66"
    well_bg = "#091920" if is_dark else "#F9FBFA"
    text_main = palette["text_primary"]
    text_muted = palette["text_secondary"]
    divider_col = palette["border"]

    obs_well_fill_top = min(obs_y, bottom_y - 4)
    pred_well_fill_top = min(pred_y, bottom_y - 4)
    well_top_y = min(surface_y - 22.0, obs_y - 10.0, pred_y - 10.0, 38.0)

    svg_markup = f"""
    <div class="forecast-svg-frame">
        <svg viewBox="0 0 560 330" width="560" height="330" role="img"
             aria-labelledby="fc-depth-svg-title"
             style="width:100%;height:auto;display:block;">
            <title id="fc-depth-svg-title">Conceptual side-by-side groundwater depth comparison on an identical vertical scale: last recorded depth {observed_mbgl:.2f} m MBGL versus predicted next-observation depth {predicted_mbgl:.2f} m MBGL.</title>

            <!-- Left Column Background: Last Recorded -->
            <rect x="0" y="0" width="279" height="{surface_y:.1f}" fill="{sky_bg}" />
            <rect x="0" y="{surface_y:.1f}" width="279" height="{max(0.0, obs_y - surface_y):.1f}" fill="{unsat_bg}" />
            <rect x="0" y="{max(surface_y, obs_y):.1f}" width="279" height="{max(0.0, bottom_y - max(surface_y, obs_y)):.1f}" fill="{sat_obs_bg}" />

            <!-- Right Column Background: Predicted Next -->
            <rect x="281" y="0" width="279" height="{surface_y:.1f}" fill="{sky_bg}" />
            <rect x="281" y="{surface_y:.1f}" width="279" height="{max(0.0, pred_y - surface_y):.1f}" fill="{unsat_bg}" />
            <rect x="281" y="{max(surface_y, pred_y):.1f}" width="279" height="{max(0.0, bottom_y - max(surface_y, pred_y)):.1f}" fill="{sat_pred_bg}" />

            <!-- Center Panel Divider -->
            <line x1="280" y1="0" x2="280" y2="{bottom_y:.1f}" stroke="{divider_col}" stroke-width="2" />

            <!-- Ground Surface (0.0 m) Across Identical Scale -->
            <line x1="0" y1="{surface_y:.1f}" x2="560" y2="{surface_y:.1f}" stroke="{ground_stroke}" stroke-width="3" />
            <text x="8" y="{surface_y - 8:.1f}" fill="{text_muted}" font-size="9.5" font-weight="600">Ground Surface (0.0 m)</text>
            <text x="288" y="{surface_y - 8:.1f}" fill="{text_muted}" font-size="9.5" font-weight="600">Ground Surface (0.0 m)</text>

            <!-- Panel Titles -->
            <text x="140" y="22" text-anchor="middle" fill="{text_main}" font-size="12.5" font-weight="700">Last Recorded ({html.escape(obs_date_str)})</text>
            <text x="420" y="22" text-anchor="middle" fill="{text_main}" font-size="12.5" font-weight="700">Predicted Next Observation</text>

            <!-- Left Monitoring Well -->
            <rect x="122" y="{well_top_y:.1f}" width="36" height="{bottom_y - well_top_y - 6:.1f}" fill="{well_bg}" stroke="{well_wall}" stroke-width="2.5" rx="3" />
            <rect x="124" y="{obs_well_fill_top:.1f}" width="32" height="{max(0.0, bottom_y - obs_well_fill_top - 8):.1f}" fill="{obs_col}" opacity="0.72" />
            <line x1="0" y1="{obs_y:.1f}" x2="279" y2="{obs_y:.1f}" stroke="{obs_col}" stroke-width="2.2" stroke-dasharray="6 4" />
            <rect x="166" y="{max(surface_y + 4, min(bottom_y - 28, obs_y - 24)):.1f}" width="102" height="22" rx="4" fill="{palette['bg_surface']}" stroke="{obs_col}" stroke-width="1.2" />
            <text x="217" y="{max(surface_y + 4, min(bottom_y - 28, obs_y - 24)) + 15:.1f}" text-anchor="middle" fill="{text_main}" font-size="11.5" font-weight="700">{observed_mbgl:.2f} m MBGL</text>
            <text x="14" y="{bottom_y - 10:.1f}" fill="{text_muted}" font-size="10.5" font-weight="600">Saturated Zone</text>

            <!-- Right Monitoring Well -->
            <rect x="402" y="{well_top_y:.1f}" width="36" height="{bottom_y - well_top_y - 6:.1f}" fill="{well_bg}" stroke="{well_wall}" stroke-width="2.5" rx="3" />
            <rect x="404" y="{pred_well_fill_top:.1f}" width="32" height="{max(0.0, bottom_y - pred_well_fill_top - 8):.1f}" fill="{pred_col}" opacity="0.72" />
            <line x1="281" y1="{pred_y:.1f}" x2="560" y2="{pred_y:.1f}" stroke="{pred_col}" stroke-width="2.2" stroke-dasharray="6 4" />
            <rect x="446" y="{max(surface_y + 4, min(bottom_y - 28, pred_y - 24)):.1f}" width="102" height="22" rx="4" fill="{palette['bg_surface']}" stroke="{pred_col}" stroke-width="1.2" />
            <text x="497" y="{max(surface_y + 4, min(bottom_y - 28, pred_y - 24)) + 15:.1f}" text-anchor="middle" fill="{text_main}" font-size="11.5" font-weight="700">{predicted_mbgl:.2f} m MBGL</text>
            <text x="294" y="{bottom_y - 10:.1f}" fill="{text_muted}" font-size="10.5" font-weight="600">Saturated Zone</text>

            <!-- Footer Caption Bar -->
            <rect x="0" y="296" width="560" height="34" fill="{palette['bg_secondary']}" />
            <text x="280" y="317" text-anchor="middle" fill="{text_muted}" font-size="10.8" font-weight="500">Conceptual depth comparison (shared vertical scale: {min_depth:.1f} to {max_depth:.1f} m) · Not a physical aquifer simulation</text>
        </svg>
    </div>
    """
    st.markdown(_compact_html(svg_markup), unsafe_allow_html=True)


def render_pipeline_architecture_svg(theme: str = "light") -> None:
    """Render concise machine learning research pipeline SVG diagram."""
    palette = get_theme_palette(theme)
    is_dark = theme == "dark"
    box_bg = palette["bg_surface"]
    box_border = palette["border"]
    accent = "#35D0C1" if is_dark else "#13877F"
    text_main = palette["text_primary"]
    text_sub = palette["text_secondary"]

    nodes = [
        ("1. Multi-Source Data", "CGWB + ERA5-Land + SoilGrids"),
        ("2. Engineering", "H09 Compact (16 predictors)"),
        ("3. Point Forecast", "Track A Gradient Boosting"),
        ("4. Next Observation", "Discrete Event Depth (MBGL)"),
        ("5. Uncertainty", "Separate q10–q90 Quantiles"),
        ("6. Advisories", "Decision Support Context"),
    ]
    rects = []
    arrows = []
    for idx, (title, sub) in enumerate(nodes):
        col_i = idx % 3
        row_i = idx // 3
        x = 16 + col_i * 252
        y = 14 + row_i * 92
        rects.append(
            f'<rect x="{x}" y="{y}" width="224" height="68" rx="8" fill="{box_bg}" stroke="{accent if idx == 2 else box_border}" stroke-width="{2 if idx == 2 else 1.3}" />'
            f'<text x="{x + 12}" y="{y + 26}" fill="{text_main}" font-size="12.5" font-weight="700">{html.escape(title)}</text>'
            f'<text x="{x + 12}" y="{y + 46}" fill="{text_sub}" font-size="10.8">{html.escape(sub)}</text>'
        )
        if col_i < 2:
            ax1 = x + 224
            ax2 = ax1 + 28
            ay = y + 34
            arrows.append(
                f'<line x1="{ax1}" y1="{ay}" x2="{ax2 - 4}" y2="{ay}" stroke="{accent}" stroke-width="2" />'
                f'<polygon points="{ax2 - 6},{ay - 4} {ax2},{ay} {ax2 - 6},{ay + 4}" fill="{accent}" />'
            )

    # Row connector from node 3 (index 2) down to node 4 (index 3)
    svg_html = f"""
    <div class="forecast-svg-frame" style="margin-bottom: 12px;">
        <svg viewBox="0 0 760 190" width="760" height="190" role="img"
             aria-labelledby="fc-arch-title" style="width:100%;height:auto;display:block;">
            <title id="fc-arch-title">BhujalDrishti Track A forecasting pipeline from historical data through preprocessing, Gradient Boosting inference, quantile uncertainty, and decision support.</title>
            <rect x="0" y="0" width="760" height="190" fill="{palette['bg_secondary']}" rx="10" />
            {''.join(arrows)}
            {''.join(rects)}
        </svg>
    </div>
    """
    st.markdown(_compact_html(svg_html), unsafe_allow_html=True)


def render_plotly_forecast_history(
    station_df: pd.DataFrame,
    station_name: str,
    pred_val: float,
    lower_b: float,
    upper_b: float,
    pred_date: pd.Timestamp,
    scenario_val: float | None = None,
    rain_factor: int = 0,
    median_days: int = 92,
    theme: str = "light",
) -> None:
    """Render interactive Plotly historical depth series plus discrete next-observation forecast."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    sorted_df = station_df.sort_values("date").copy()
    sorted_df["date"] = pd.to_datetime(sorted_df["date"])

    fig = go.Figure()

    # 1. Historical measurements
    fig.add_trace(
        go.Scatter(
            x=sorted_df["date"],
            y=sorted_df["gw_level_mbgl"],
            mode="lines+markers",
            name="Historical measurements",
            line=dict(color=palette["blue_accent"], width=2.1),
            marker=dict(size=6, color=palette["blue_accent"]),
            hovertemplate=(
                f"<b>{station_name} (Measured)</b><br>"
                "Date: %{x|%d %b %Y}<br>"
                "Depth: %{y:.2f} m MBGL<extra></extra>"
            ),
        )
    )

    last_date = sorted_df["date"].iloc[-1]
    last_val = float(sorted_df["gw_level_mbgl"].iloc[-1])

    # Highlight last measured depth
    fig.add_trace(
        go.Scatter(
            x=[last_date],
            y=[last_val],
            mode="markers",
            name="Last measured depth",
            marker=dict(
                size=10,
                color=palette["teal_accent"],
                line=dict(width=2, color=palette["bg_surface"]),
            ),
            hovertemplate=(
                f"<b>{station_name} (Last measured)</b><br>"
                "Date: %{x|%d %b %Y}<br>"
                "Depth: %{y:.2f} m MBGL<extra></extra>"
            ),
        )
    )

    # 2. Dashed connector + estimated prediction range bar + predicted diamond
    fig.add_trace(
        go.Scatter(
            x=[last_date, pred_date],
            y=[last_val, pred_val],
            mode="lines",
            name=f"Expected survey period (~{median_days}d median)",
            line=dict(color="#D9A044", width=2.2, dash="dash"),
            hoverinfo="skip",
        )
    )

    err_plus = max(0.0, float(upper_b) - float(pred_val))
    err_minus = max(0.0, float(pred_val) - float(lower_b))
    fig.add_trace(
        go.Scatter(
            x=[pred_date],
            y=[pred_val],
            mode="markers",
            name=f"Predicted depth ({pred_val:.2f} m) + est. range",
            marker=dict(
                symbol="diamond",
                size=12,
                color="#D9A044",
                line=dict(width=1.6, color=palette["text_primary"]),
            ),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[err_plus],
                arrayminus=[err_minus],
                color="#D9A044",
                thickness=2.2,
                width=7,
            ),
            hovertemplate=(
                f"<b>{station_name} (Next survey prediction)</b><br>"
                f"Expected survey period: ~{pred_date.strftime('%b %Y')} (~{median_days}d median)<br>"
                f"Predicted depth: {pred_val:.2f} m MBGL<br>"
                f"Estimated prediction range: {lower_b:.2f}–{upper_b:.2f} m<extra></extra>"
            ),
        )
    )

    # Optional scenario overlay if slider != 0
    if scenario_val is not None and rain_factor != 0:
        scen_col = "#13877F" if theme == "light" else "#35D0C1"
        fig.add_trace(
            go.Scatter(
                x=[pred_date],
                y=[scenario_val],
                mode="markers",
                name=f"Scenario ({rain_factor:+d}%): {scenario_val:.2f} m",
                marker=dict(
                    symbol="square",
                    size=10,
                    color=scen_col,
                    line=dict(width=1.4, color=palette["text_primary"]),
                ),
                hovertemplate=(
                    f"<b>Scenario ({rain_factor:+d}%)</b><br>"
                    f"Predicted depth: {scenario_val:.2f} m MBGL<extra></extra>"
                ),
            )
        )

    x_span = [sorted_df["date"].min(), pred_date]
    fig.add_trace(
        go.Scatter(
            x=x_span,
            y=[4.0, 4.0],
            mode="lines",
            name="Shallow threshold (4.0 m)",
            line=dict(color="#13877F", width=1.3, dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_span,
            y=[8.0, 8.0],
            mode="lines",
            name="Deep threshold (8.0 m)",
            line=dict(color="#D75C5C", width=1.3, dash="dot"),
            hoverinfo="skip",
        )
    )

    _plotly_layout_base(fig, palette, theme, height=440)
    fig.update_yaxes(
        autorange="reversed",
        title_text="Groundwater depth (m MBGL)",
        title_standoff=15,
        automargin=True,
    )
    fig.update_xaxes(
        title_text="Observation date",
        title_standoff=15,
        automargin=True,
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_uncertainty_interval(
    pred_val: float,
    pred_q10: float,
    pred_q90: float,
    lower_b: float,
    upper_b: float,
    station_name: str,
    theme: str = "light",
) -> None:
    """Render compact horizontal Plotly uncertainty interval visualization distinguishing GB point vs quantiles."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    fig = go.Figure()

    # Quantile span bar
    fig.add_trace(
        go.Scatter(
            x=[lower_b, upper_b],
            y=[station_name, station_name],
            mode="lines",
            name=f"Experimental q10–q90 Interval ({lower_b:.2f}–{upper_b:.2f} m)",
            line=dict(color="#D9A044", width=14),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pred_q10, pred_q90],
            y=[station_name, station_name],
            mode="markers",
            name="Quantile Bounds (q10 / q90 Models)",
            marker=dict(size=10, symbol="line-ns-open", color=palette["text_primary"], line=dict(width=2.5)),
            hovertemplate="Quantile estimate: %{x:.2f} m MBGL<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pred_val],
            y=[station_name],
            mode="markers",
            name=f"Point Forecast (GB Regressor: {pred_val:.2f} m)",
            marker=dict(size=13, symbol="diamond", color="#13877F", line=dict(width=1.8, color="#FFFFFF")),
            hovertemplate=f"<b>Gradient Boosting Point Estimate</b><br>{pred_val:.2f} m MBGL<extra></extra>",
        )
    )

    _plotly_layout_base(fig, palette, theme, height=165)
    fig.update_layout(margin=dict(l=85, r=30, t=48, b=48))
    fig.update_yaxes(title_text="", showticklabels=True, automargin=True)
    fig.update_xaxes(
        title_text="Groundwater depth (m MBGL)",
        title_standoff=10,
        automargin=True,
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_sensitivity_curve(
    curve_df: pd.DataFrame,
    active_factor: int,
    baseline_val: float,
    station_name: str,
    theme: str = "light",
) -> None:
    """Render actual Track A model sensitivity curve across -50% to +50% PE/moisture scaling."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=curve_df["factor"],
            y=curve_df["pred_val"],
            mode="lines+markers",
            name="Model Point Estimate across Adjustments",
            line=dict(color=palette["teal_accent"], width=2.4),
            marker=dict(size=6, color=palette["teal_accent"]),
            customdata=curve_df[["pe_multiplier", "lower_b", "upper_b"]],
            hovertemplate=(
                f"<b>{station_name} · Adjustment %{{x:+d}}%</b><br>"
                "ERA5 PE multiplier: %{customdata[0]:.2f}×<br>"
                "Predicted depth: %{y:.2f} m MBGL<br>"
                "q10–q90 band: %{customdata[1]:.2f}–%{customdata[2]:.2f} m<extra></extra>"
            ),
        )
    )

    # Highlight Baseline 0% & Active Scenario
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[baseline_val],
            mode="markers",
            name=f"Baseline (0%): {baseline_val:.2f} m",
            marker=dict(size=10, color=palette["blue_accent"], line=dict(width=1.5, color="#FFFFFF")),
        )
    )
    active_row = curve_df[curve_df["factor"] == active_factor]
    if not active_row.empty:
        ay = float(active_row["pred_val"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=[active_factor],
                y=[ay],
                mode="markers",
                name=f"Selected ({active_factor:+d}%): {ay:.2f} m",
                marker=dict(size=13, symbol="diamond", color="#D9A044", line=dict(width=1.8, color=palette["text_primary"])),
            )
        )

    _plotly_layout_base(fig, palette, theme, height=400)
    fig.update_yaxes(
        autorange="reversed",
        title_text="Predicted groundwater depth (m MBGL)",
        title_standoff=15,
        automargin=True,
    )
    fig.update_xaxes(
        title_text="Hypothetical Moisture / Climate Adjustment (%)",
        title_standoff=15,
        automargin=True,
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_model_comparison(
    comp_df: pd.DataFrame,
    metric_col: str = "RMSE",
    theme: str = "light",
) -> None:
    """Render interactive Plotly bar chart comparing Track A models and baselines."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    ascending = metric_col == "R2"
    sorted_df = comp_df.sort_values(metric_col, ascending=ascending).reset_index(drop=True)

    colors = [
        "#13877F" if str(m) == "A_gradient_boosting" else ("#D9A044" if "Baseline" in str(c) else palette["blue_accent"])
        for m, c in zip(sorted_df["Model"], sorted_df["Category"])
    ]
    direction_hint = "Higher is better" if metric_col == "R2" else "Lower is better"

    fig = go.Figure(
        go.Bar(
            x=sorted_df[metric_col],
            y=sorted_df["Model"],
            orientation="h",
            marker_color=colors,
            customdata=sorted_df[["Configuration", "MAE", "RMSE", "R2", "Samples"]],
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "MAE: %{customdata[1]:.3f} m<br>"
                "RMSE: %{customdata[2]:.3f} m<br>"
                "R²: %{customdata[3]:.3f}<br>"
                "Test samples: n=%{customdata[4]}<extra></extra>"
            ),
        )
    )
    _plotly_layout_base(fig, palette, theme, height=390)
    fig.update_xaxes(
        title_text=f"Track A Held-Out Test {metric_col} ({direction_hint})",
        title_standoff=15,
        automargin=True,
    )
    fig.update_yaxes(title_text="", automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_observed_vs_predicted(eval_preds_df: pd.DataFrame, theme: str = "light") -> None:
    """Render observed vs predicted scatter plot from Track A held-out test evaluations."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    fig = go.Figure()

    max_v = float(max(eval_preds_df["Actual_GWL"].max(), eval_preds_df["Predicted_GWL"].max(), 12.0))
    fig.add_trace(
        go.Scatter(
            x=[0, max_v],
            y=[0, max_v],
            mode="lines",
            name="1:1 Reference Line",
            line=dict(color=palette["text_muted"], width=1.6, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_preds_df["Actual_GWL"],
            y=eval_preds_df["Predicted_GWL"],
            mode="markers",
            name="Held-Out Test Events (n=88)",
            marker=dict(
                size=8,
                color="#13877F",
                opacity=0.82,
                line=dict(width=1, color=palette["bg_surface"]),
            ),
            customdata=eval_preds_df[["Station", "next_observation_date", "residual"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Observed: %{x:.2f} m MBGL<br>"
                "Predicted: %{y:.2f} m MBGL<br>"
                "Residual (Pred−Obs): %{customdata[2]:+.2f} m<extra></extra>"
            ),
        )
    )

    _plotly_layout_base(fig, palette, theme, height=400)
    fig.update_xaxes(title_text="Observed groundwater depth (m MBGL)", title_standoff=15, automargin=True)
    fig.update_yaxes(title_text="Predicted groundwater depth (m MBGL)", title_standoff=15, automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_residuals(eval_preds_df: pd.DataFrame, theme: str = "light") -> None:
    """Render held-out Track A prediction residual histogram (Predicted minus Observed)."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    fig = go.Figure(
        go.Histogram(
            x=eval_preds_df["residual"],
            nbinsx=18,
            name="Residuals (Pred − Obs)",
            marker_color=palette["blue_accent"],
            marker_line_color=palette["bg_surface"],
            marker_line_width=1,
            opacity=0.85,
            hovertemplate="Residual bin: %{x:.2f} m<br>Count: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#13877F", line_width=1.6)
    _plotly_layout_base(fig, palette, theme, height=400)
    fig.update_xaxes(title_text="Residual: Predicted minus Observed (m)", title_standoff=15, automargin=True)
    fig.update_yaxes(title_text="Test observation count", title_standoff=15, automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_feature_importance(imp_df: pd.DataFrame, theme: str = "light") -> None:
    """Render horizontal Plotly bar chart of global feature importances grouped by category."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    cat_colors = {
        "Historical groundwater depth": "#123D46" if theme == "light" else "#58B9E8",
        "Seasonal indicators": "#13877F",
        "Climate and evaporative demand": "#D9A044",
        "Soil properties": "#64748B" if theme == "light" else "#94A3B8",
    }

    fig = go.Figure()
    for cat in imp_df["category"].unique():
        sub = imp_df[imp_df["category"] == cat]
        fig.add_trace(
            go.Bar(
                x=sub["importance_pct"],
                y=sub["label"],
                orientation="h",
                name=cat,
                marker_color=cat_colors.get(cat, "#13877F"),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"Category: {cat}<br>"
                    "Global relative importance: %{x:.1f}%<extra></extra>"
                ),
            )
        )

    _plotly_layout_base(fig, palette, theme, height=430)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Relative impurity importance (%)", title_standoff=15, automargin=True)
    fig.update_yaxes(title_text="", automargin=True, categoryorder="total ascending")
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_validation_timeseries(
    val_df: pd.DataFrame,
    station_label: str,
    theme: str = "light",
) -> None:
    """Render actual (solid teal) vs predicted (dashed amber) held-out test time series."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    sorted_df = val_df.sort_values(["station_name", "target_observation_date"]).copy()
    is_single_station = sorted_df["station_name"].nunique() == 1

    teal_col = "#13877F" if theme == "light" else "#35D0C1"
    amber_col = "#D9A044"

    fig = go.Figure()

    if is_single_station:
        fig.add_trace(
            go.Scatter(
                x=list(sorted_df["target_observation_date"]) + list(sorted_df["target_observation_date"])[::-1],
                y=list(sorted_df["upper_quantile_q90"]) + list(sorted_df["lower_quantile_q10"])[::-1],
                fill="toself",
                fillcolor="rgba(217, 160, 68, 0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="q10–q90 Quantile Range",
                hoverinfo="skip",
            )
        )

    # Plot discrete per-station lines so unrelated monitoring stations never bridge chronologically
    if is_single_station:
        fig.add_trace(
            go.Scatter(
                x=sorted_df["target_observation_date"].tolist(),
                y=sorted_df["actual_observed_depth"].tolist(),
                mode="lines+markers",
                name="Actual CGWB Observations",
                line=dict(color=teal_col, width=2.4),
                marker=dict(size=6.5, color=teal_col),
                customdata=sorted_df[["station_name", "prediction_cutoff_date", "absolute_error"]],
                hovertemplate=(
                    "<b>%{customdata[0]} — Actual CGWB</b><br>"
                    "Target Date: %{x|%d %b %Y}<br>"
                    "Anchor Date: %{customdata[1]|%d %b %Y}<br>"
                    "Observed Depth: %{y:.2f} m MBGL<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sorted_df["target_observation_date"].tolist(),
                y=sorted_df["predicted_depth"].tolist(),
                mode="lines+markers",
                name="Gradient Boosting Predictions",
                line=dict(color=amber_col, width=2.2, dash="dash"),
                marker=dict(size=6.5, symbol="diamond", color=amber_col),
                customdata=sorted_df[["station_name", "prediction_cutoff_date", "absolute_error"]],
                hovertemplate=(
                    "<b>%{customdata[0]} — Predicted</b><br>"
                    "Target Date: %{x|%d %b %Y}<br>"
                    "Anchor Date: %{customdata[1]|%d %b %Y}<br>"
                    "Predicted Depth: %{y:.2f} m MBGL<br>"
                    "Abs Error: %{customdata[2]:.2f} m<extra></extra>"
                ),
            )
        )
    else:
        for st_idx, (_, grp) in enumerate(sorted_df.groupby("station_name", sort=True)):
            show_leg = st_idx == 0
            fig.add_trace(
                go.Scatter(
                    x=grp["target_observation_date"].tolist(),
                    y=grp["actual_observed_depth"].tolist(),
                    mode="lines+markers",
                    legendgroup="actual_cgwb",
                    showlegend=show_leg,
                    name="Actual CGWB Observations",
                    line=dict(color=teal_col, width=1.8),
                    marker=dict(size=5.5, color=teal_col),
                    customdata=grp[["station_name", "prediction_cutoff_date", "absolute_error"]],
                    hovertemplate=(
                        "<b>%{customdata[0]} — Actual CGWB</b><br>"
                        "Target Date: %{x|%d %b %Y}<br>"
                        "Anchor Date: %{customdata[1]|%d %b %Y}<br>"
                        "Observed Depth: %{y:.2f} m MBGL<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=grp["target_observation_date"].tolist(),
                    y=grp["predicted_depth"].tolist(),
                    mode="lines+markers",
                    legendgroup="pred_gb",
                    showlegend=show_leg,
                    name="Gradient Boosting Predictions",
                    line=dict(color=amber_col, width=1.6, dash="dash"),
                    marker=dict(size=5.5, symbol="diamond", color=amber_col),
                    customdata=grp[["station_name", "prediction_cutoff_date", "absolute_error"]],
                    hovertemplate=(
                        "<b>%{customdata[0]} — Predicted</b><br>"
                        "Target Date: %{x|%d %b %Y}<br>"
                        "Anchor Date: %{customdata[1]|%d %b %Y}<br>"
                        "Predicted Depth: %{y:.2f} m MBGL<br>"
                        "Abs Error: %{customdata[2]:.2f} m<extra></extra>"
                    ),
                )
            )

    _plotly_layout_base(fig, palette, theme, height=420)
    fig.update_layout(margin=dict(l=85, r=30, t=88, b=65))
    fig.update_xaxes(title_text="Target observation date", title_standoff=15, automargin=True)
    fig.update_yaxes(
        title_text="Groundwater depth (m MBGL)",
        title_standoff=15,
        automargin=True,
        autorange="reversed",
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)


def render_plotly_validation_scatter(
    val_df: pd.DataFrame,
    station_label: str,
    theme: str = "light",
) -> None:
    """Render observed vs predicted scatter plot with 1:1 reference line and interval membership."""
    import plotly.graph_objects as go

    palette = get_theme_palette(theme)
    lo = float(min(val_df["actual_observed_depth"].min(), val_df["predicted_depth"].min(), 0.0))
    hi = float(max(val_df["actual_observed_depth"].max(), val_df["predicted_depth"].max(), 12.0)) + 0.5

    in_band = val_df[val_df["within_q10_q90"]]
    out_band = val_df[~val_df["within_q10_q90"]]

    fig = go.Figure()
    if not in_band.empty:
        fig.add_trace(
            go.Scatter(
                x=in_band["actual_observed_depth"],
                y=in_band["predicted_depth"],
                mode="markers",
                name="Inside q10–q90 Interval",
                marker=dict(size=8, color="#13877F", opacity=0.88),
                customdata=in_band[["station_name", "target_observation_date", "absolute_error"]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]|%d %b %Y})<br>"
                    "Actual: %{x:.2f} m | Pred: %{y:.2f} m<br>"
                    "Abs Error: %{customdata[2]:.2f} m<extra></extra>"
                ),
            )
        )
    if not out_band.empty:
        fig.add_trace(
            go.Scatter(
                x=out_band["actual_observed_depth"],
                y=out_band["predicted_depth"],
                mode="markers",
                name="Outside q10–q90 Interval",
                marker=dict(size=8, symbol="x", color="#D75C5C", opacity=0.88),
                customdata=out_band[["station_name", "target_observation_date", "absolute_error"]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]|%d %b %Y})<br>"
                    "Actual: %{x:.2f} m | Pred: %{y:.2f} m<br>"
                    "Abs Error: %{customdata[2]:.2f} m<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="1:1 Reference Line",
            line=dict(color="#D9A044", width=1.8, dash="dash"),
            hoverinfo="skip",
        )
    )

    _plotly_layout_base(fig, palette, theme, height=420)
    fig.update_layout(margin=dict(l=85, r=30, t=88, b=65))
    fig.update_xaxes(title_text="Actual observed depth (m MBGL)", title_standoff=15, automargin=True)
    fig.update_yaxes(title_text="Predicted depth (m MBGL)", title_standoff=15, automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=_PLOTLY_CONFIG)
