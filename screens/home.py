"""Redesigned Home page screen for BhujalDrishti."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components.depth_explorer import render_depth_explorer
from components.home_sections import (
    render_did_you_know_section,
    render_explore_platform_section,
    render_hero_section,
    render_home_footer,
    render_research_at_a_glance,
    render_sdg_section,
)
from components.sidebar import navigate_to
from styles.theme import get_current_theme


def render_home_screen(df: pd.DataFrame, models: dict | None = None) -> None:
    """Render the scientific storytelling Home page for BhujalDrishti."""
    del models  # Preserved in signature for uniform screen routing
    active_theme = get_current_theme()

    # A. Hero Section
    render_hero_section(on_navigate=navigate_to)
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # G. Contributing to Sustainable Development (elevated above Research at a Glance)
    render_sdg_section()
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # B. Research at a Glance
    render_research_at_a_glance(df)
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # C. Did You Know? — Groundwater Awareness
    render_did_you_know_section()
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # E. Interactive Groundwater Depth Explorer
    render_depth_explorer(theme=active_theme)
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # F. Explore the Platform
    render_explore_platform_section(on_navigate=navigate_to)
    st.markdown('<div class="home-section-spacer"></div>', unsafe_allow_html=True)

    # H. Minimal Footer
    render_home_footer()
