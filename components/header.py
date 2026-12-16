"""Global research header banner and telemetry specifications component."""
import streamlit as st


def render_research_header(theme: str = "light") -> None:
    """Render the compact top research banner and collapsible telemetry specifications."""
    st.markdown("""
    <div class="research-header">
        <div class="header-left">
            <div class="header-icon-box">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path>
                </svg>
            </div>
            <div class="header-titles">
                <div class="header-main-title">BhujalDrishti &nbsp;<span class="header-title-sep">| JalRakshak AI</span></div>
                <div class="header-subtitle">Multimodal GIS & Hydrological Forecasting Decision Support</div>
            </div>
        </div>
        <div class="header-badges">
            <span class="badge-prototype">Research Prototype</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Preserved Monitoring Network & Hydrogeological Specifications in clean collapsible format
    with st.expander("Monitoring Network & Hydrogeological Specifications", expanded=False):
        st.markdown("""
        <div class="telemetry-grid">
            <div class="telemetry-card">
                <div class="telemetry-card-label">Jurisdiction</div>
                <div class="telemetry-card-value">Purandar Taluka (Pune, MH)</div>
            </div>
            <div class="telemetry-card">
                <div class="telemetry-card-label">Administrative Area</div>
                <div class="telemetry-card-value">~1,105 km²</div>
            </div>
            <div class="telemetry-card">
                <div class="telemetry-card-label">Aquifer Formation</div>
                <div class="telemetry-card-value">Deccan Basalt Flows</div>
            </div>
            <div class="telemetry-card">
                <div class="telemetry-card-label">CGWB Monitoring</div>
                <div class="telemetry-card-value">11 In-situ Observation Wells</div>
            </div>
            <div class="telemetry-card">
                <div class="telemetry-card-label">Environmental Covariates</div>
                <div class="telemetry-card-value">IMD 0.25° Rain + SoilGrids + ERA5-Land</div>
            </div>
            <div class="telemetry-card">
                <div class="telemetry-card-label">Active Forecast Model</div>
                <div class="telemetry-card-value">Track A Gradient Boosting (H09_soil_climate_compact)</div>
            </div>
            <div class="telemetry-card telemetry-card-wide">
                <div class="telemetry-card-label">Validation Split</div>
                <div class="telemetry-card-value">Zero-Target-Leakage Chronological Split (Train: 1996–2014 [n=417], Val: 2015–2018 [n=85], Test: 2019–2023 [n=88])</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

