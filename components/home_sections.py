"""Modular section components for the redesigned BhujalDrishti Home page."""
from __future__ import annotations

import base64
import html
import json
import mimetypes
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st
from PIL import Image

from components.icons import svg_icon

MANIFEST_PATH = Path("assets/source_manifest.json")


@st.cache_data
def load_source_manifest(manifest_path: str = str(MANIFEST_PATH)) -> dict:
    """Load and cache the institutional image, fact, and SDG manifest."""
    path = Path(manifest_path)
    if not path.exists():
        return {"images": [], "facts": [], "sdgs": []}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_local_image_meta(local_path: str) -> dict:
    """Encode a local asset as a data URI and extract pixel dimensions."""
    path = Path(local_path)
    if not path.exists():
        return {"uri": "", "width": 800, "height": 600}

    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type:
        mime_type = "image/jpeg"

    raw_bytes = path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")

    width, height = 800, 600
    try:
        with Image.open(path) as img:
            width, height = img.size
    except Exception:
        pass

    return {
        "uri": f"data:{mime_type};base64,{b64}",
        "width": width,
        "height": height,
    }


def compute_research_glance_metrics(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute the four headline dataset metrics dynamically from historical records."""
    if df is None or df.empty:
        return [
            {"label": "Monitoring Stations", "value": "0", "sub": "Purandar Taluka CGWB network"},
            {"label": "Historical Observations", "value": "0", "sub": "Manual depth soundings"},
            {"label": "Study Period", "value": "N/A", "sub": "Multi-decadal record"},
            {"label": "Forecast-Ready Stations", "value": "0", "sub": "10+ recorded observations"},
        ]

    station_col = "station" if "station" in df.columns else "Station"
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()

    n_stations = int(df[station_col].nunique())
    n_obs = int(len(df))
    if not dates.empty:
        study_period = f"{int(dates.min().year)}–{int(dates.max().year)}"
    else:
        study_period = "1996–2023"

    station_counts = df.groupby(station_col).size()
    forecast_ready = int((station_counts >= 10).sum())

    return [
        {
            "label": "Monitoring Stations",
            "value": f"{n_stations}",
            "sub": "CGWB wells in Purandar Taluka",
        },
        {
            "label": "Historical Observations",
            "value": f"{n_obs:,}",
            "sub": "Discrete in-situ well soundings",
        },
        {
            "label": "Study Period",
            "value": study_period,
            "sub": "Multi-decadal seasonal record",
        },
        {
            "label": "Forecast-Ready Stations",
            "value": f"{forecast_ready}",
            "sub": f"Stations with 10+ observations (of {n_stations})",
        },
    ]


def _compact_html(raw_html: str) -> str:
    """Strip leading whitespace per line so Markdown never interprets HTML as code blocks."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_hero_section(on_navigate: Callable[[str], None]) -> None:
    """Render Section A: Editorial hero section with local landscape photo and CTAs."""
    manifest = load_source_manifest()
    images_by_id = {img["id"]: img for img in manifest.get("images", [])}
    hero_meta = images_by_id.get("hero_purandar", {})
    hero_img = load_local_image_meta(hero_meta.get("local_path", "assets/images/hero_purandar_landscape.jpg"))

    pin_icon = svg_icon("map-pin", size=14, cls="ui-icon ui-icon-accent")
    attribution_text = html.escape(
        hero_meta.get("attribution", "Purandar hills and agricultural valley, Pune District")
    )
    img_title = html.escape(hero_meta.get("title", "Purandar Taluka landscape, Pune, Maharashtra"))
    img_url = html.escape(hero_meta.get("original_url", "#"))

    hero_img_html = ""
    if hero_img["uri"]:
        hero_img_html = (
            f'<img src="{hero_img["uri"]}" '
            f'alt="View across Purandar hills and rural agricultural valley in Pune District, Maharashtra, India" '
            f'width="{hero_img["width"]}" height="{hero_img["height"]}" '
            f'fetchpriority="high" decoding="async" class="home-hero-photo" />'
        )

    col_copy, col_media = st.columns([1.12, 0.98], gap="large")

    with col_copy:
        st.markdown(
            _compact_html(
                f"""
                <section class="home-hero-copy" aria-labelledby="home-hero-title">
                    <div class="home-hero-location">
                        {pin_icon}
                        <span>Purandar, Pune, Maharashtra, India</span>
                    </div>
                    <h1 id="home-hero-title" class="home-hero-title">BhujalDrishti</h1>
                    <p class="home-hero-tagline">Understanding the water beneath our feet.</p>
                    <p class="home-hero-desc">
                        An AI-powered groundwater intelligence platform integrating climate data,
                        machine learning and geospatial analysis to support sustainable groundwater management.
                    </p>
                </section>
                """
            ),
            unsafe_allow_html=True,
        )

        btn_map, btn_fc = st.columns([1.62, 1.0], gap="small")
        with btn_map:
            if st.button(
                "Explore Groundwater Map",
                icon=":material/map:",
                type="primary",
                use_container_width=False,
                key="hero_cta_map",
            ):
                on_navigate("Groundwater Map")
        with btn_fc:
            if st.button(
                "View Forecast",
                icon=":material/timeline:",
                type="secondary",
                use_container_width=False,
                key="hero_cta_forecast",
            ):
                on_navigate("Forecast")

    with col_media:
        st.markdown(
            _compact_html(
                f"""
                <div class="home-hero-media">
                    <div class="home-hero-media-frame">
                        {hero_img_html}
                        <div class="home-hero-gradient" aria-hidden="true"></div>
                    </div>
                    <div class="home-hero-credit">
                        <a href="{img_url}" target="_blank" rel="noopener noreferrer" title="{img_title}">{attribution_text}</a>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="home-hero-rule"></div>', unsafe_allow_html=True)


def render_research_at_a_glance(df: pd.DataFrame) -> None:
    """Render Section B: Four dynamic dataset summary cards and historical-data note."""
    metrics = compute_research_glance_metrics(df)

    st.markdown(
        """
        <div class="home-section-head">
            <h2 class="home-section-title">Research at a Glance</h2>
            <p class="home-section-sub">Purandar Taluka historical groundwater monitoring archive</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4, gap="medium")
    for col, metric in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="glance-card">
                    <div class="glance-card-value">{html.escape(metric['value'])}</div>
                    <div class="glance-card-label">{html.escape(metric['label'])}</div>
                    <div class="glance-card-sub">{html.escape(metric['sub'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    info_icon = svg_icon("info", size=15, cls="ui-icon ui-icon-accent")
    st.markdown(
        f"""
        <div class="home-glance-note">
            {info_icon}
            <span><b>Historical Monitoring Dataset:</b> Metrics reflect discrete seasonal CGWB manual well measurements (1996–2023) rather than live automated sensor streams.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_did_you_know_section() -> None:
    """Render Section C: Two drought and groundwater awareness news cards."""
    manifest = load_source_manifest()
    images_by_id = {img["id"]: img for img in manifest.get("images", [])}
    facts = manifest.get("facts", [])

    st.markdown(
        """
        <div class="home-section-head">
            <h2 class="home-section-title">Did You Know? — Groundwater Awareness</h2>
            <p class="home-section-sub">Drought impact across Maharashtra &amp; India — why anticipating groundwater changes matters</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not facts:
        return

    for row_start in range(0, len(facts), 2):
        row_facts = facts[row_start : row_start + 2]
        cols = st.columns(2, gap="medium")
        for col, fact in zip(cols, row_facts):
            img_meta = images_by_id.get(fact.get("image_id", ""), {})
            img_data = load_local_image_meta(img_meta.get("local_path", ""))

            topic = html.escape(fact.get("topic", ""))
            stat = html.escape(fact.get("headline_stat", ""))
            explanation = html.escape(fact.get("explanation", ""))
            org = html.escape(fact.get("source_organization", ""))
            year = html.escape(fact.get("publication_year", ""))
            pub_url = html.escape(fact.get("publication_url", "#"))
            attribution = html.escape(img_meta.get("attribution", ""))
            img_alt = html.escape(img_meta.get("title", topic))

            img_id = fact.get("image_id", "")
            media_variant = "fact-media-cover"
            if img_id == "fact_global_aquifers":
                media_variant = "fact-media-contain-dark"
            elif img_id == "fact_india_grace":
                media_variant = "fact-media-contain-light"

            img_tag = ""
            if img_data["uri"]:
                img_tag = (
                    f'<img src="{img_data["uri"]}" alt="{img_alt}" '
                    f'width="{img_data["width"]}" height="{img_data["height"]}" '
                    f'loading="lazy" decoding="async" class="fact-card-img" />'
                )

            with col:
                st.markdown(
                    _compact_html(
                        f"""
                        <article class="fact-card">
                            <div class="fact-card-media {media_variant}">
                                {img_tag}
                            </div>
                            <div class="fact-card-credit">{attribution}</div>
                            <div class="fact-card-body">
                                <div class="fact-card-topic">{topic}</div>
                                <h3 class="fact-card-stat">{stat}</h3>
                                <p class="fact-card-text">{explanation}</p>
                                <div class="fact-card-source">
                                    <span>Source: {org} ({year})</span>
                                    <a href="{pub_url}" target="_blank" rel="noopener noreferrer">Official publication &rarr;</a>
                                </div>
                            </div>
                        </article>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                with st.expander("Learn more", expanded=False):
                    st.write(fact.get("learn_more", ""))
                    st.markdown(
                        f"**Publication:** [{fact.get('publication_title', 'Source')}]({fact.get('publication_url', '#')})  \n"
                        f"**Geographic Scope:** {fact.get('geographic_scope', '')} · **Year:** {fact.get('publication_year', '')}"
                    )


def render_explore_platform_section(on_navigate: Callable[[str], None]) -> None:
    """Render Section F: Three clickable platform capability cards."""
    st.markdown(
        """
        <div class="home-section-head">
            <h2 class="home-section-title">Explore the Platform</h2>
            <p class="home-section-sub">Navigate spatial records, machine learning forecasts, and watershed guidance</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cards = [
        {
            "title": "Groundwater Map",
            "target": "Groundwater Map",
            "icon_name": "map-pin",
            "material": ":material/map:",
            "cta": "Open Groundwater Map",
            "desc": "Explore historical groundwater observations and monitoring station locations.",
            "badge": "Spatial GIS & Analytics",
        },
        {
            "title": "Forecast",
            "target": "Forecast",
            "icon_name": "trending-up",
            "material": ":material/timeline:",
            "cta": "Open Forecast",
            "desc": "Predict groundwater depth at the next recorded monitoring event using machine learning.",
            "badge": "ML Inference & Scenario Analysis",
        },
        {
            "title": "Decision Support",
            "target": "Decision Support",
            "icon_name": "shield",
            "material": ":material/eco:",
            "cta": "Open Decision Support",
            "desc": "Explore preliminary groundwater conservation and agricultural water management advisories.",
            "badge": "Watershed Advisories",
        },
    ]

    cols = st.columns(3, gap="medium")
    for col, card in zip(cols, cards):
        icon_svg = svg_icon(card["icon_name"], size=20, cls="ui-icon ui-icon-accent")
        with col:
            st.markdown(
                f"""
                <div class="platform-card">
                    <div class="platform-card-top">
                        <span class="platform-card-icon" aria-hidden="true">{icon_svg}</span>
                        <span class="platform-card-badge">{html.escape(card['badge'])}</span>
                    </div>
                    <h3 class="platform-card-title">{html.escape(card['title'])}</h3>
                    <p class="platform-card-desc">{html.escape(card['desc'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                card["cta"],
                icon=card["material"],
                type="secondary",
                use_container_width=True,
                key=f"platform_nav_{card['target'].lower().replace(' ', '_')}",
            ):
                on_navigate(card["target"])


_SDG_ACCENTS = {
    6: "#26BDE2",
    13: "#3F7E44",
    2: "#DDA63A",
}


def render_sdg_section() -> None:
    """Render Contributing to Sustainable Development (UN SDG 6, 13, 2)."""
    manifest = load_source_manifest()
    sdgs = manifest.get("sdgs", [])

    st.markdown(
        _compact_html(
            """
            <div class="home-section-head">
                <div class="sdg-section-eyebrow">Global Impact Alignment</div>
                <h2 class="home-section-title">Contributing to Sustainable Development</h2>
                <p class="home-section-sub">How multi-decadal aquifer monitoring and climate-aware forecasting in Purandar Taluka align with United Nations Sustainable Development Goals</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap="medium")
    for col, sdg in zip(cols, sdgs):
        icon_data = load_local_image_meta(sdg.get("local_icon_path", ""))
        goal_num = sdg.get("goal_number", "")
        title = html.escape(sdg.get("title", ""))
        summary = html.escape(sdg.get("alignment_summary", ""))
        url = html.escape(sdg.get("official_source_url", "https://www.un.org/sustainabledevelopment/"))
        accent = _SDG_ACCENTS.get(goal_num, "#13877F")

        icon_img = ""
        if icon_data["uri"]:
            icon_img = (
                f'<img src="{icon_data["uri"]}" '
                f'alt="United Nations Sustainable Development Goal {goal_num}: {title}" '
                f'width="{icon_data["width"]}" height="{icon_data["height"]}" '
                f'loading="lazy" decoding="async" class="sdg-card-icon" />'
            )

        with col:
            st.markdown(
                _compact_html(
                    f"""
                    <div class="sdg-card sdg-card-featured" style="border-top: 4px solid {accent};">
                        <div class="sdg-card-body">
                            <div class="sdg-card-header">
                                {icon_img}
                                <div>
                                    <div class="sdg-card-goal" style="color: {accent};">Goal {goal_num}</div>
                                    <h3 class="sdg-card-title">{title}</h3>
                                </div>
                            </div>
                            <p class="sdg-card-desc">{summary}</p>
                        </div>
                        <a href="{url}" target="_blank" rel="noopener noreferrer" class="sdg-card-link">UN Goal {goal_num} overview &rarr;</a>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.markdown(
        _compact_html(
            """
            <p class="sdg-disclaimer">
                Official UN Sustainable Development Goal icons are shown strictly for educational and research-context purposes under UN SDG communications guidelines. Their inclusion does not imply United Nations endorsement, partnership, or certification.
            </p>
            """
        ),
        unsafe_allow_html=True,
    )


def render_home_footer() -> None:
    """Render Section H: Minimal research footer with expandable methodology, credits, and limitations."""
    manifest = load_source_manifest()
    images = manifest.get("images", [])
    facts = manifest.get("facts", [])

    st.markdown(
        """
        <footer class="home-footer">
            <div class="home-footer-header">
                <h2 class="home-footer-title">About the Research &amp; Attributions</h2>
                <span class="home-footer-meta">BhujalDrishti · Purandar Taluka, Pune District, Maharashtra</span>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.expander("Research Methodology", expanded=False):
            st.markdown(
                """
                - **Modeling Paradigm:** Next-observation forecasting from historical well soundings (`lag_gw_1`), seasonal indicators, ERA5-Land meteorological drivers (90-day & 365-day temperature and potential evaporation), static SoilGrids horizons, and IMD gridded rainfall lookbacks.
                - **Active Model:** Gradient Boosting Regressor (`A_gradient_boosting`) evaluated under grouped spatial-and-temporal splits, paired with uncalibrated `q10–q90` quantile intervals (`A_q10`, `A_q90`).
                - **Analytical Scope:** Supports scenario sensitivity analysis and station-level historical visualization across CGWB wells in Purandar Taluka.
                """
            )
        with st.expander("Data Sources", expanded=False):
            st.markdown(
                """
                - **Groundwater Depth Soundings:** Central Ground Water Board (CGWB) discrete monitoring records (1996–2023, 11 stations, 680 records).
                - **Rainfall:** India Meteorological Department (IMD) gridded daily precipitation aggregated into 30–365 day lookbacks (IDW interpolated; 4 peripheral wells flagged as grid-extrapolated).
                - **Climate & Soil:** Copernicus ERA5-Land meteorological aggregates and ISRIC SoilGrids v2 properties.
                """
            )
        with st.expander("Research Limitations", expanded=False):
            st.markdown(
                """
                - **Discrete Historical Data:** Records represent manual periodic well soundings rather than live continuous telemetry.
                - **Extrapolation Caution:** Quantile interval bounds are empirical scenario estimates calibrated on historical records and cannot account for unrecorded local pumping changes or fracture-zone discontinuities.
                - **Project Depth Tiers:** Shallow (< 4 m), Moderate (4–8 m), and Deep (> 8 m) categories are BhujalDrishti physical reference tiers rather than official CGWB groundwater exploitation classifications.
                """
            )

    with col_right:
        with st.expander("Institutional References", expanded=False):
            for fact in facts:
                st.markdown(
                    f"- **{fact.get('source_organization')} ({fact.get('publication_year')}):** "
                    f"[{fact.get('publication_title')}]({fact.get('publication_url')})"
                )
            st.markdown(
                "- **United Nations:** [Sustainable Development Goals Communications Materials](https://www.un.org/sustainabledevelopment/news/communications-material/)"
            )

        with st.expander("Image Credits & Licenses", expanded=False):
            for img in images:
                st.markdown(
                    f"- **{img.get('title')}** — {img.get('creator')} ({img.get('source_organization')}). "
                    f"License: [{img.get('license')}]({img.get('license_url', '#')}) · "
                    f"[Original Source]({img.get('original_url', '#')})"
                )
