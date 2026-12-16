"""Interactive bidirectional Leaflet map component for Groundwater Explorer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from components.icons import svg_icon
from services.data_loader import get_depth_tier_category, get_status

_LEAFLET_COMPONENT_DIR = Path(__file__).resolve().parent / "leaflet_explorer"
_BOUNDARY_GEOJSON_PATH = Path("assets/geo/purandar_boundary.geojson")

_leaflet_explorer = components.declare_component(
    "leaflet_explorer",
    path=str(_LEAFLET_COMPONENT_DIR),
)

_EXPLORER_COLORS = {
    "Shallow": "#13877F",
    "Moderate": "#D9A044",
    "Deep": "#D75C5C",
    "Unknown": "#64748B",
}

# Verified WGS 84 geographic bounds for Purandar Taluka / Pune District study area
_PURANDAR_LAT_MIN, _PURANDAR_LAT_MAX = 17.5, 19.2
_PURANDAR_LON_MIN, _PURANDAR_LON_MAX = 73.2, 75.0


def validate_station_coordinates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split monitoring stations into geographically valid Purandar records and excluded invalid records.

    Does not modify original DataFrame coordinate values.
    """
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame()
    lat = pd.to_numeric(df.get("latitude"), errors="coerce")
    lon = pd.to_numeric(df.get("longitude"), errors="coerce")
    valid_mask = (
        lat.notna()
        & lon.notna()
        & (lat != 0)
        & (lon != 0)
        & (lat >= _PURANDAR_LAT_MIN)
        & (lat <= _PURANDAR_LAT_MAX)
        & (lon >= _PURANDAR_LON_MIN)
        & (lon <= _PURANDAR_LON_MAX)
    )
    return df[valid_mask].copy(), df[~valid_mask].copy()


@st.cache_data
def load_purandar_boundary_geojson() -> dict | None:
    """Load and validate the local Purandar Taluka ADM3 boundary GeoJSON (EPSG:4326 [lon, lat])."""
    if not _BOUNDARY_GEOJSON_PATH.exists():
        return None
    with _BOUNDARY_GEOJSON_PATH.open("r", encoding="utf-8") as fh:
        gj = json.load(fh)

    if gj.get("type") != "FeatureCollection" or not gj.get("features"):
        return None
    feat = gj["features"][0]
    props = feat.get("properties", {})
    if "purand" not in str(props.get("shapeName", "")).lower():
        return None
    geom = feat.get("geometry", {})
    gtype = geom.get("type")
    if gtype not in ("Polygon", "MultiPolygon"):
        return None
    polys = [geom["coordinates"]] if gtype == "Polygon" else geom["coordinates"]
    for poly in polys:
        for pt in poly[0]:
            lon, lat = float(pt[0]), float(pt[1])
            if not (_PURANDAR_LON_MIN <= lon <= _PURANDAR_LON_MAX and _PURANDAR_LAT_MIN <= lat <= _PURANDAR_LAT_MAX):
                return None
    return gj


def render_groundwater_map(
    filtered_stations: pd.DataFrame,
    selected_station: str | None = None,
    center: tuple[float, float] = (18.28, 74.12),
    zoom: int = 11,
    theme: str = "light",
    basemap: str = "street",
    show_boundary: bool = True,
    reset_seq: int = 0,
    filter_sig: str = "default",
    idw_overlay: dict[str, Any] | None = None,
    selected_date_label: str = "",
) -> dict[str, Any] | None:
    """Render interactive Leaflet GIS workspace with active/unavailable station markers,
    clipped same-date IDW (p=2) surface, continuous depth legend, and boundary layer.
    """
    del center, zoom  # Extent is fit automatically to validated monitoring stations without resetting on clicks

    stations_json: list[dict[str, Any]] = []
    valid_stations, _ = validate_station_coordinates(filtered_stations)

    for _, row in valid_stations.iterrows():
        raw_depth = row.get("gw_level_mbgl")
        has_is_active_col = "is_active" in row.index
        is_active = bool(row["is_active"]) if has_is_active_col else pd.notnull(raw_depth)
        is_active = bool(is_active and pd.notnull(raw_depth))

        obs_date_display = selected_date_label or (
            pd.to_datetime(row["date"]).strftime("%d %B %Y") if pd.notnull(row.get("date")) else "—"
        )

        if is_active:
            depth = float(raw_depth)
            status, color, _ = get_status(depth)
            tier_cat = get_depth_tier_category(depth)
            marker_color = _EXPLORER_COLORS.get(tier_cat, color)
            obs_dt = pd.to_datetime(row["date"])
            date_str = f"{obs_dt.day} {obs_dt.strftime('%B %Y')}"
            obs_year = int(obs_dt.year)
            is_recent = obs_year >= 2023

            prev_depth = row.get("prev_gw_level_mbgl")
            prev_date = row.get("prev_date")
            change = row.get("depth_change_m")
            days = row.get("days_elapsed")

            prev_depth_str = f"{prev_depth:.2f} m" if pd.notnull(prev_depth) else "—"
            prev_date_str = pd.to_datetime(prev_date).strftime("%d-%b-%Y") if pd.notnull(prev_date) else "—"

            is_zendewadi = row["station"] == "Zendewadi"
            flag = " (6.0-yr gap)" if is_zendewadi else ""
            if pd.isna(change):
                change_str = "— (Single / baseline record)"
                interpretation = "No immediately preceding observation recorded prior to this date."
            elif change > 0:
                change_str = f"+{change:.2f} m (Deeper){flag}"
                interpretation = (
                    f"Water table deepened by +{change:.2f} m (water level fell) compared to previous historical observation."
                )
            elif change < 0:
                change_str = f"{change:.2f} m (Shallower){flag}"
                interpretation = (
                    f"Water table became shallower by {abs(change):.2f} m (water level rose) compared to previous historical observation."
                )
            else:
                change_str = f"0.00 m (Unchanged){flag}"
                interpretation = "Water table depth remained unchanged between observations."

            if pd.isna(days) or days is None:
                elapsed_str = "—"
            else:
                days_int = int(days)
                if is_zendewadi or days_int >= 2000:
                    elapsed_str = f"{days_int:,} days (6.0-yr gap)"
                    interpretation += " Spans 2,206-day (6.0-yr) observation gap."
                elif days_int > 365:
                    yrs = days_int / 365.25
                    elapsed_str = f"{days_int} days ({yrs:.1f}-yr gap)"
                else:
                    elapsed_str = f"{days_int} days"

            availability_status = f"Observed on {date_str}"
        else:
            depth = None
            status = "No observation on date"
            color = "#8E9EA4"
            marker_color = "#8E9EA4"
            date_str = obs_date_display
            obs_year = None
            is_recent = False
            prev_depth_str = "—"
            prev_date_str = "—"
            change_str = "—"
            elapsed_str = "—"
            availability_status = "No observation available for the selected date."
            interpretation = availability_status

        is_extrapolated = bool(row.get("is_rainfall_extrapolated", 0))
        if is_extrapolated:
            warn_svg = svg_icon("alert", size=14)
            extrap_notice_html = (
                f'<div class="popup-alert alert-warn"><span>{warn_svg}</span>'
                "<div><b>Rainfall Lookback:</b> Station is outside the four-point rainfall grid spatial coverage; "
                "rainfall estimates require spatial inverse-distance weighting extrapolation.</div></div>"
            )
        else:
            ok_svg = svg_icon("check", size=14)
            extrap_notice_html = (
                f'<div class="popup-alert alert-succ"><span>{ok_svg}</span>'
                "<div><b>Rainfall Lookback:</b> Station is within the four-point rainfall grid spatial coverage; "
                "rainfall estimates interpolated from adjacent grid points.</div></div>"
            )

        stations_json.append(
            {
                "name": str(row["station"]),
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"]),
                "is_active": is_active,
                "depth": depth,
                "status": status,
                "color": color,
                "marker_color": marker_color,
                "date": date_str,
                "obs_year": obs_year,
                "is_recent": is_recent,
                "season": str(row.get("season_tag", "—")) if pd.notnull(row.get("season_tag")) else "—",
                "prev_depth": prev_depth_str,
                "prev_date": prev_date_str,
                "change": change_str,
                "elapsed": elapsed_str,
                "availability_status": availability_status,
                "interpretation": interpretation,
                "is_extrapolated": is_extrapolated,
                "extrap_notice": extrap_notice_html,
            }
        )

    boundary_geojson = load_purandar_boundary_geojson() if show_boundary else None

    safe_idw: dict[str, Any] | None = None
    if idw_overlay and idw_overlay.get("available"):
        safe_idw = {
            "available": True,
            "power": float(idw_overlay.get("power", 2.0)),
            "vmin": float(idw_overlay["vmin"]),
            "vmax": float(idw_overlay["vmax"]),
            "contributing_count": int(idw_overlay.get("contributing_count", 0)),
            "clipped_to_taluka": bool(idw_overlay.get("clipped_to_taluka", False)),
            "image_data_url": idw_overlay["image_data_url"],
            "image_bounds": idw_overlay["image_bounds"],
            "clip_geojson": idw_overlay.get("clip_geojson"),
        }

    return _leaflet_explorer(
        stations=stations_json,
        selected_station=selected_station,
        theme=theme,
        basemap=basemap,
        show_boundary=show_boundary,
        boundary_geojson=boundary_geojson,
        idw_overlay=safe_idw,
        reset_seq=reset_seq,
        filter_sig=filter_sig,
        key="purandar_leaflet_explorer",
        default=None,
    )
