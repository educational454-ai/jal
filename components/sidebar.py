"""Sidebar navigation and branding component."""
import streamlit as st
from styles.theme import get_current_theme
from components.icons import svg_icon

NAV_ITEMS = [
    ("Home", ":material/home:"),
    ("Groundwater Map", ":material/map:"),
    ("Forecast", ":material/timeline:"),
    ("Decision Support", ":material/eco:"),
]

VALID_SCREENS = [item[0] for item in NAV_ITEMS]


def get_active_screen() -> str:
    """Return the active screen stored in session state, defaulting to Home."""
    screen = st.session_state.get("active_screen", "Home")
    if screen not in VALID_SCREENS:
        screen = "Home"
        st.session_state["active_screen"] = screen
    return screen


def navigate_to(screen: str) -> None:
    """Switch the active screen in session state and rerun when changed."""
    if screen not in VALID_SCREENS:
        return
    if st.session_state.get("active_screen") != screen:
        st.session_state["active_screen"] = screen
        st.rerun()


def _set_theme(theme_name: str) -> None:
    """Switch active Light/Dark theme inside on_click without interrupting widget state."""
    st.session_state["app_theme"] = theme_name


def render_sidebar() -> str:
    """Render the application sidebar with branding, theme switcher, and navigation.

    Returns:
        The label of the currently selected screen.
    """
    active_screen = get_active_screen()

    with st.sidebar:
        droplet = svg_icon("droplet", size=18, cls="ui-icon ui-icon-accent")
        st.markdown(f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-name">{droplet}<span>BhujalDrishti</span></div>
            <div class="sidebar-brand-tagline">JalRakshak AI · Groundwater Intelligence</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sidebar-nav-label">Appearance</div>', unsafe_allow_html=True)
        # Compact Light / Dark Segmented Theme Switcher (on_click preserves downstream page widgets)
        current_theme = get_current_theme()
        col_light, col_dark = st.columns(2, gap="small")
        with col_light:
            st.button(
                "Light",
                icon=":material/light_mode:",
                type="primary" if current_theme == "light" else "secondary",
                use_container_width=True,
                key="theme_btn_light",
                on_click=_set_theme,
                args=("light",),
            )
        with col_dark:
            st.button(
                "Dark",
                icon=":material/dark_mode:",
                type="primary" if current_theme == "dark" else "secondary",
                use_container_width=True,
                key="theme_btn_dark",
                on_click=_set_theme,
                args=("dark",),
            )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-nav-label">Navigation</div>', unsafe_allow_html=True)

        # Clean Icon-Based Sidebar Navigation
        for label, icon_name in NAV_ITEMS:
            is_active = active_screen == label
            if st.button(
                label,
                icon=icon_name,
                type="primary" if is_active else "secondary",
                use_container_width=True,
                key=f"nav_btn_{label.lower().replace(' ', '_')}",
            ):
                navigate_to(label)

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # Quiet editorial footer note
        st.markdown("""
        <div class="sidebar-footer">
            <div class="sidebar-footer-title">Research Prototype</div>
            <div class="sidebar-footer-sub">Purandar Taluka · Historical CGWB Records (1996–2023)</div>
        </div>
        """, unsafe_allow_html=True)

    return active_screen

