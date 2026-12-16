"""Overview screen compatibility wrapper delegating to the redesigned Home page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from screens.analytics import (
    render_rainfall_relationship_content,
    render_seasonal_analysis_content,
)
from screens.home import render_home_screen


def render_overview_screen(df: pd.DataFrame, models: dict) -> None:
    """Delegate the legacy Overview entry point to the redesigned Home screen."""
    render_home_screen(df, models)


def render_seasonal_analysis_section(df: pd.DataFrame, theme: str = "light") -> None:
    """Render collapsible Seasonal Groundwater Analysis section (backward compatibility wrapper)."""
    with st.expander("Seasonal Groundwater Analysis", expanded=False):
        render_seasonal_analysis_content(df, theme=theme)


def render_rainfall_relationship_section(df: pd.DataFrame, theme: str = "light") -> None:
    """Render collapsible Rainfall & Groundwater Relationship section (backward compatibility wrapper)."""
    with st.expander("Rainfall & Groundwater Relationship", expanded=False):
        render_rainfall_relationship_content(df, theme=theme)
