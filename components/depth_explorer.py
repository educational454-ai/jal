"""Interactive educational groundwater depth cross-section explorer component."""
import streamlit as st
from styles.theme import get_theme_palette


def _depth_category_style(depth_m: float) -> tuple[str, str, str]:
    """Return (label, accent_hex, explanation) for project physical depth categories."""
    if depth_m < 4.0:
        return (
            "Shallow (< 4.0 m MBGL)",
            "#13877F",
            "Water table sits close to the land surface."
        )
    if depth_m <= 8.0:
        return (
            "Moderate (4.0–8.0 m MBGL)",
            "#D9A044",
            "Water table sits at an intermediate depth below ground."
        )
    return (
        "Deep (> 8.0 m MBGL)",
        "#D75C5C",
        "Water table lies deeper underground below the land surface."
    )


def render_depth_explorer(theme: str = "light") -> None:
    """Render Section E: Interactive Groundwater Depth (MBGL) Cross-Section Explorer."""
    palette = get_theme_palette(theme)
    is_dark = theme == "dark"

    st.markdown(
        '<div class="home-section-header">'
        '<h2 class="home-section-title">Interactive Groundwater Depth Explorer</h2>'
        '<p class="home-section-sub">Adjust the water table depth below to see how Metres Below Ground Level (MBGL) translates into subsurface saturation. A larger MBGL value means groundwater is deeper below the ground surface.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    col_ctrl, col_viz = st.columns([1.05, 1.95], gap="large")

    with col_ctrl:
        if "home_depth_explorer_slider" not in st.session_state:
            st.session_state["home_depth_explorer_slider"] = 5.5
        depth_m = float(
            st.slider(
                "Simulated Water Table Depth (m MBGL)",
                min_value=0.5,
                max_value=15.0,
                step=0.5,
                format="%.1f m",
                key="home_depth_explorer_slider",
                help="Slide right for a larger MBGL value (deeper water table) or left for a smaller MBGL value (shallower water table).",
            )
        )

        cat_label, cat_color, cat_desc = _depth_category_style(depth_m)

        status_html = (
            f'<div class="explorer-status-card" style="border-left: 4px solid {cat_color};">'
            f'<div class="explorer-status-eyebrow">Project Physical Category</div>'
            f'<div class="explorer-status-badge" style="color: {cat_color};">{cat_label}</div>'
            f'<div class="explorer-depth-readout">{depth_m:.1f} <span>m MBGL</span></div>'
            f'<p class="explorer-status-desc">{cat_desc}</p>'
            f'<div class="explorer-legend-list">'
            f'<div class="explorer-legend-row"><span class="explorer-dot" style="background:#13877F;"></span><span><b>Shallow:</b> below 4.0 m MBGL</span></div>'
            f'<div class="explorer-legend-row"><span class="explorer-dot" style="background:#D9A044;"></span><span><b>Moderate:</b> 4.0–8.0 m MBGL</span></div>'
            f'<div class="explorer-legend-row"><span class="explorer-dot" style="background:#D75C5C;"></span><span><b>Deep:</b> above 8.0 m MBGL</span></div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(status_html, unsafe_allow_html=True)

    # Coordinate mapping in SVG viewBox (760 x 350):
    # Ground surface y = 84 px corresponds to 0.0 m MBGL
    # Bottom of illustration y = 314 px corresponds to 16.0 m MBGL
    surface_y = 84.0
    bottom_y = 314.0
    max_scale_m = 16.0
    wt_y = surface_y + (depth_m / max_scale_m) * (bottom_y - surface_y)

    sky_bg = "#0A1B24" if is_dark else "#EDF4F3"
    unsat_bg = "#2A251D" if is_dark else "#EFE6D5"
    sat_bg = "#0E3440" if is_dark else "#CBE6E4"
    ground_stroke = "#4D8B6F" if is_dark else "#2F7A57"
    text_main = palette["text_primary"]
    text_muted = palette["text_secondary"]
    well_wall = "#7FA1AA" if is_dark else "#455A64"
    well_interior = "#091920" if is_dark else "#F8FAFB"
    crack_color = "#1F4F5E" if is_dark else "#95C3C0"

    unsat_mid_y = (surface_y + wt_y) / 2.0
    sat_mid_y = (wt_y + bottom_y) / 2.0
    dim_mid_y = (surface_y + wt_y) / 2.0

    svg_html = f"""
    <div class="explorer-svg-frame">
        <svg viewBox="0 0 760 350" width="760" height="350" role="img"
             aria-labelledby="depth-explorer-title"
             style="width:100%;height:auto;display:block;">
            <title id="depth-explorer-title">Educational groundwater cross-section showing ground surface, monitoring well, unsaturated zone, water table at {depth_m:.1f} m MBGL, and saturated zone.</title>

            <!-- Sky / Above Ground -->
            <rect x="0" y="0" width="760" height="{surface_y}" fill="{sky_bg}" rx="10" />

            <!-- Unsaturated Zone (0 m to Water Table) -->
            <rect x="0" y="{surface_y}" width="760" height="{wt_y - surface_y:.1f}" fill="{unsat_bg}" />

            <!-- Saturated Zone (Water Table to Bottom) -->
            <rect x="0" y="{wt_y:.1f}" width="760" height="{bottom_y - wt_y:.1f}" fill="{sat_bg}" />

            <!-- Subtle fractured basalt/pore texture in saturated zone -->
            <g stroke="{crack_color}" stroke-width="1.2" opacity="0.65">
                <line x1="40" y1="{min(bottom_y - 12, wt_y + 18):.1f}" x2="180" y2="{min(bottom_y - 8, wt_y + 24):.1f}" />
                <line x1="250" y1="{min(bottom_y - 10, wt_y + 30):.1f}" x2="360" y2="{min(bottom_y - 6, wt_y + 22):.1f}" />
                <line x1="450" y1="{min(bottom_y - 14, wt_y + 20):.1f}" x2="660" y2="{min(bottom_y - 10, wt_y + 28):.1f}" />
                <line x1="90" y1="{bottom_y - 16:.1f}" x2="220" y2="{bottom_y - 12:.1f}" />
                <line x1="510" y1="{bottom_y - 18:.1f}" x2="700" y2="{bottom_y - 14:.1f}" />
            </g>

            <!-- Ground Surface Line & Label -->
            <line x1="0" y1="{surface_y}" x2="760" y2="{surface_y}" stroke="{ground_stroke}" stroke-width="3.5" />
            <text x="26" y="{surface_y - 12}" fill="{text_main}" font-size="13" font-weight="700">Ground Surface (0.0 m)</text>

            <!-- Simple surface vegetation accent -->
            <path d="M90 {surface_y} q-4 -14 -12 -18 q10 2 14 10 q3 -12 10 -16 q-3 12 -6 24 z" fill="{ground_stroke}" opacity="0.85" />
            <path d="M650 {surface_y} q-3 -12 -10 -15 q8 2 12 8 q3 -10 8 -13 q-2 10 -5 20 z" fill="{ground_stroke}" opacity="0.85" />

            <!-- Monitoring Well Structure -->
            <rect x="334" y="48" width="42" height="{bottom_y - 54:.1f}" fill="{well_interior}" stroke="{well_wall}" stroke-width="3" rx="3" />
            <!-- Well Cap / Rim -->
            <rect x="328" y="42" width="54" height="9" fill="{well_wall}" rx="2" />
            <!-- Water Column inside Monitoring Well -->
            <rect x="336" y="{wt_y:.1f}" width="38" height="{bottom_y - wt_y - 8:.1f}" fill="#13877F" opacity="0.72" />
            <!-- Well Label -->
            <text x="355" y="31" text-anchor="middle" fill="{text_main}" font-size="13" font-weight="700">Monitoring Well</text>

            <!-- Water Table Horizon Line -->
            <line x1="0" y1="{wt_y:.1f}" x2="760" y2="{wt_y:.1f}" stroke="{cat_color}" stroke-width="2.5" stroke-dasharray="7 5" />
            <!-- Inverted triangle water-table symbol -->
            <polygon points="405,{wt_y - 10:.1f} 419,{wt_y - 10:.1f} 412,{wt_y:.1f}" fill="{cat_color}" />
            <text x="428" y="{wt_y - 7:.1f}" fill="{cat_color}" font-size="13" font-weight="700">Water Table ({depth_m:.1f} m MBGL)</text>

            <!-- MBGL Vertical Dimension Marker (Ground Surface -> Water Table) -->
            <line x1="298" y1="{surface_y + 2}" x2="298" y2="{wt_y - 2:.1f}" stroke="{cat_color}" stroke-width="2.2" />
            <line x1="290" y1="{surface_y + 2}" x2="306" y2="{surface_y + 2}" stroke="{cat_color}" stroke-width="2.2" />
            <line x1="290" y1="{wt_y - 2:.1f}" x2="306" y2="{wt_y - 2:.1f}" stroke="{cat_color}" stroke-width="2.2" />
            <rect x="186" y="{max(surface_y + 4, dim_mid_y - 12):.1f}" width="102" height="24" rx="5" fill="{palette['bg_surface']}" stroke="{cat_color}" stroke-width="1.2" />
            <text x="237" y="{max(surface_y + 4, dim_mid_y - 12) + 16:.1f}" text-anchor="middle" fill="{text_main}" font-size="12" font-weight="700">{depth_m:.1f} m MBGL</text>

            <!-- Zone Labels -->
            <text x="20" y="{max(surface_y + 18, unsat_mid_y - 4):.1f}" fill="{text_muted}" font-size="12.5" font-weight="600">Unsaturated Zone{'<tspan x="20" dy="15" font-size="11" font-weight="500">(soil &amp; air pores)</tspan>' if (wt_y - surface_y) >= 38 else ''}</text>
            <text x="428" y="{min(bottom_y - 16, sat_mid_y + 4):.1f}" fill="{text_main}" font-size="13" font-weight="700">Saturated Zone (groundwater-filled pores &amp; fractures)</text>

            <!-- Bottom Frame Border -->
            <rect x="0" y="314" width="760" height="36" fill="{palette['bg_secondary']}" />
            <text x="26" y="336" fill="{text_muted}" font-size="11.5" font-weight="500">Educational cross-section illustration (not to scale) · Larger MBGL values indicate a deeper water table</text>
        </svg>
    </div>
    """

    with col_viz:
        compact_svg = "\n".join(line.strip() for line in svg_html.splitlines() if line.strip())
        st.markdown(compact_svg, unsafe_allow_html=True)

    st.caption(
        "Educational illustration only — not a physical aquifer simulation. "
        "Shallow (< 4 m), Moderate (4–8 m), and Deep (> 8 m MBGL) bands are project-defined reference categories, "
        "not official CGWB groundwater exploitation classifications."
    )
