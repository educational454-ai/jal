"""Date-consistent Spatial Groundwater Intelligence & IDW (p=2) Interpolation Service.

Ensures every IDW spatial estimate uses groundwater observations belonging strictly
to the same selected observation date—never combining observations from different
dates/years or forward-filling missing stations.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import ConvexHull
from shapely import contains_xy
from shapely.geometry import MultiPoint, mapping, shape

from components.map_view import validate_station_coordinates
from services.data_loader import get_depth_tier_category

# Continuous depth colour ramp matching BhujalDrishti palette:
# Shallow (teal #13877F) -> transition -> Moderate (amber #D9A044) -> Deep (muted red #D75C5C)
_RAMP_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (19, 135, 127)),
    (0.35, (92, 168, 138)),
    (0.65, (217, 160, 68)),
    (1.00, (215, 92, 92)),
]

IDW_METHODOLOGY_NOTE = (
    "IDW interpolation (p = 2) using observations collected on the selected date. "
    "Interpolated values are exploratory spatial estimates and are subject to "
    "monitoring station density and geographical coverage."
)


def format_date_human(dt_val: Any) -> str:
    """Format a date cleanly without leading day zeros (e.g., '10 May 2023', '5 November 1996')."""
    ts = pd.to_datetime(dt_val)
    return f"{ts.day} {ts.strftime('%B %Y')}"


def _to_local_meters(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Project WGS84 lat/lon points into local tangent-plane meters for geometry checks."""
    lat0 = float(np.mean(lats))
    lon0 = float(np.mean(lons))
    x_m = (lons - lon0) * 111320.0 * np.cos(np.radians(lat0))
    y_m = (lats - lat0) * 110574.0
    return np.column_stack([x_m, y_m])


def check_non_collinear_stations(active_df: pd.DataFrame) -> tuple[bool, str, pd.DataFrame]:
    """Validate >= 3 distinct, non-collinear locations; merge exact duplicate coordinates by mean depth."""
    if active_df is None or active_df.empty:
        return False, "No active observations on the selected date.", pd.DataFrame()

    clean = active_df.copy()
    clean["gw_level_mbgl"] = pd.to_numeric(clean["gw_level_mbgl"], errors="coerce")
    clean = clean.dropna(subset=["gw_level_mbgl"])
    clean, _ = validate_station_coordinates(clean)
    if clean.empty:
        return False, "No observations with valid coordinates on the selected date.", pd.DataFrame()

    clean["_coord_key"] = (
        clean["latitude"].round(6).astype(str) + "|" + clean["longitude"].round(6).astype(str)
    )
    unique_pts = (
        clean.groupby("_coord_key", as_index=False)
        .agg(
            station=("station", lambda s: ", ".join(sorted(set(map(str, s))))),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            gw_level_mbgl=("gw_level_mbgl", "mean"),
        )
        .drop(columns=["_coord_key"])
    )

    if len(unique_pts) < 3:
        return (
            False,
            f"Only {len(unique_pts)} distinct monitoring location(s) available; at least 3 non-collinear locations are required for IDW interpolation.",
            unique_pts,
        )

    pts_m = _to_local_meters(
        unique_pts["latitude"].to_numpy(dtype=float),
        unique_pts["longitude"].to_numpy(dtype=float),
    )
    centered = pts_m - np.mean(pts_m, axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    if len(s_vals) < 2 or s_vals[0] <= 1e-6 or (s_vals[1] / s_vals[0]) < 1e-3:
        return (
            False,
            "Selected monitoring locations are nearly collinear and cannot form a valid 2D convex hull.",
            unique_pts,
        )

    try:
        hull = ConvexHull(pts_m)
        if float(hull.volume) < 1e5:  # < 0.1 km^2 in 2D planar coordinates
            return (
                False,
                "Selected monitoring locations span too narrow an area for 2D convex hull interpolation.",
                unique_pts,
            )
    except Exception:
        return False, "Monitoring locations cannot form a valid 2D convex hull.", unique_pts

    return True, "Suitable for IDW interpolation.", unique_pts


def list_observation_dates(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return all available observation dates sorted descending chronologically with suitability flags."""
    if df is None or df.empty:
        return []

    valid = df.copy()
    valid["gw_level_mbgl"] = pd.to_numeric(valid["gw_level_mbgl"], errors="coerce")
    valid = valid.dropna(subset=["date", "gw_level_mbgl"])
    valid, _ = validate_station_coordinates(valid)
    if valid.empty:
        return []

    valid["date_dt"] = pd.to_datetime(valid["date"])
    valid["date_iso"] = valid["date_dt"].dt.strftime("%Y-%m-%d")

    records: list[dict[str, Any]] = []
    for date_iso, grp in valid.groupby("date_iso", sort=False):
        dt_val = grp["date_dt"].iloc[0]
        n_st = int(grp["station"].nunique())
        suitable, reason, _ = check_non_collinear_stations(grp)
        date_human = format_date_human(dt_val)
        st_word = "station" if n_st == 1 else "stations"
        records.append(
            {
                "date_iso": str(date_iso),
                "date_dt": dt_val,
                "date_label": date_human,
                "station_count": n_st,
                "is_idw_suitable": bool(suitable),
                "suitability_reason": reason,
                "display_label": f"{date_human} — {n_st} {st_word}",
            }
        )

    records.sort(key=lambda r: r["date_dt"], reverse=True)
    return records


def select_default_observation_date(date_records: list[dict[str, Any]]) -> str | None:
    """Pick the most recent observation date with >= 3 distinct non-collinear monitoring locations."""
    if not date_records:
        return None
    for rec in date_records:
        if rec.get("is_idw_suitable"):
            return rec["date_iso"]
    return date_records[0]["date_iso"]


def build_master_station_registry(df: pd.DataFrame) -> pd.DataFrame:
    """Build canonical table of all monitoring stations with verified coordinates and archive counts."""
    if df is None or df.empty:
        return pd.DataFrame()
    valid, _ = validate_station_coordinates(df)
    if valid.empty:
        return pd.DataFrame()
    sorted_df = valid.sort_values(["station", "date"]).copy()
    reg = (
        sorted_df.groupby("station", as_index=False)
        .agg(
            latitude=("latitude", "last"),
            longitude=("longitude", "last"),
            total_station_records=("date", "count"),
            is_rainfall_extrapolated=("is_rainfall_extrapolated", "last"),
        )
        .sort_values("station")
        .reset_index(drop=True)
    )
    return reg


def build_date_station_snapshot(df: pd.DataFrame, selected_date_iso: str) -> pd.DataFrame:
    """Return all network stations annotated strictly for selected_date_iso without carry-forward."""
    registry = build_master_station_registry(df)
    if registry.empty or not selected_date_iso:
        return pd.DataFrame()

    timeline = df.copy()
    timeline["date"] = pd.to_datetime(timeline["date"])
    timeline = timeline.sort_values(["station", "date"]).reset_index(drop=True)
    timeline["date_iso"] = timeline["date"].dt.strftime("%Y-%m-%d")
    timeline["prev_date"] = timeline.groupby("station")["date"].shift(1)
    timeline["prev_gw_level_mbgl"] = timeline.groupby("station")["gw_level_mbgl"].shift(1)
    timeline["depth_change_m"] = timeline["gw_level_mbgl"] - timeline["prev_gw_level_mbgl"]
    timeline["days_elapsed"] = (timeline["date"] - timeline["prev_date"]).dt.days

    date_rows = timeline[timeline["date_iso"] == selected_date_iso].copy()
    if not date_rows.empty:
        # Collapse duplicate rows on same station/date if any exist without distorting coordinates
        date_rows = (
            date_rows.groupby("station", as_index=False)
            .agg(
                gw_level_mbgl=("gw_level_mbgl", "mean"),
                date=("date", "first"),
                season_tag=("season_tag", "first"),
                prev_date=("prev_date", "first"),
                prev_gw_level_mbgl=("prev_gw_level_mbgl", "first"),
                depth_change_m=("depth_change_m", "first"),
                days_elapsed=("days_elapsed", "first"),
                rainfall_idw_sum_90d=("rainfall_idw_sum_90d", "first"),
                rainfall_idw_sum_365d=("rainfall_idw_sum_365d", "first"),
            )
        )
        date_rows["rain_90d"] = date_rows["rainfall_idw_sum_90d"]
        date_rows["rain_365d"] = date_rows["rainfall_idw_sum_365d"]

    merged = registry.merge(date_rows, on="station", how="left")
    merged["selected_date_iso"] = selected_date_iso
    merged["selected_date_label"] = format_date_human(selected_date_iso)
    merged["is_active"] = merged["gw_level_mbgl"].notna()
    merged["availability_status"] = np.where(
        merged["is_active"],
        "Observed on selected date",
        "No observation available for the selected date.",
    )
    return merged.sort_values("station").reset_index(drop=True)


def compute_coverage_summary(snapshot_df: pd.DataFrame, selected_date_iso: str) -> dict[str, Any]:
    """Compute exact coverage and observed depth summary for a single-date snapshot."""
    date_label = format_date_human(selected_date_iso) if selected_date_iso else "—"
    if snapshot_df is None or snapshot_df.empty:
        return {
            "selected_date_iso": selected_date_iso,
            "selected_date_label": date_label,
            "total_stations": 0,
            "contributing_stations": 0,
            "coverage_pct": 0.0,
            "min_depth_m": None,
            "max_depth_m": None,
            "shallow": 0,
            "moderate": 0,
            "deep": 0,
        }

    total_n = int(len(snapshot_df))
    active = snapshot_df[snapshot_df["is_active"]].copy()
    contrib_n = int(len(active))
    cov_pct = round((contrib_n / total_n) * 100.0, 2) if total_n > 0 else 0.0

    if contrib_n > 0:
        depths = pd.to_numeric(active["gw_level_mbgl"], errors="coerce").dropna()
        min_d = round(float(depths.min()), 2) if not depths.empty else None
        max_d = round(float(depths.max()), 2) if not depths.empty else None
        cats = depths.apply(get_depth_tier_category)
        shallow_n = int((cats == "Shallow").sum())
        mod_n = int((cats == "Moderate").sum())
        deep_n = int((cats == "Deep").sum())
    else:
        min_d = max_d = None
        shallow_n = mod_n = deep_n = 0

    return {
        "selected_date_iso": selected_date_iso,
        "selected_date_label": date_label,
        "total_stations": total_n,
        "contributing_stations": contrib_n,
        "coverage_pct": cov_pct,
        "min_depth_m": min_d,
        "max_depth_m": max_d,
        "shallow": shallow_n,
        "moderate": mod_n,
        "deep": deep_n,
    }


def _haversine_distances_m(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    st_lats: np.ndarray,
    st_lons: np.ndarray,
) -> np.ndarray:
    """Vectorized WGS84 spherical geodesic distance in meters of shape (N_grid, N_stations)."""
    earth_r_m = 6371000.0
    phi1 = np.radians(grid_lats)[:, None]
    lam1 = np.radians(grid_lons)[:, None]
    phi2 = np.radians(st_lats)[None, :]
    lam2 = np.radians(st_lons)[None, :]

    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_r_m * np.arcsin(np.sqrt(a))


def _colorize_depth_grid(
    values: np.ndarray,
    inside_mask: np.ndarray,
    vmin: float,
    vmax: float,
    alpha_val: int = 185,
) -> np.ndarray:
    """Map interpolated depth matrix to RGBA array matching continuous Teal->Amber->Red palette."""
    h, w = values.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    span = vmax - vmin
    if span <= 1e-6:
        t = np.full_like(values, 0.5, dtype=float)
    else:
        t = np.clip((values - vmin) / span, 0.0, 1.0)

    stops_t = np.array([s[0] for s in _RAMP_STOPS], dtype=float)
    stops_r = np.array([s[1][0] for s in _RAMP_STOPS], dtype=float)
    stops_g = np.array([s[1][1] for s in _RAMP_STOPS], dtype=float)
    stops_b = np.array([s[1][2] for s in _RAMP_STOPS], dtype=float)

    valid_t = t[inside_mask]
    rgba[..., 0][inside_mask] = np.clip(np.interp(valid_t, stops_t, stops_r), 0, 255).astype(np.uint8)
    rgba[..., 1][inside_mask] = np.clip(np.interp(valid_t, stops_t, stops_g), 0, 255).astype(np.uint8)
    rgba[..., 2][inside_mask] = np.clip(np.interp(valid_t, stops_t, stops_b), 0, 255).astype(np.uint8)
    rgba[..., 3][inside_mask] = alpha_val
    return rgba


def compute_idw_surface(
    active_df: pd.DataFrame,
    boundary_geojson: dict | None = None,
    clip_to_boundary: bool = True,
    power: float = 2.0,
    grid_size: int = 210,
) -> dict[str, Any]:
    """Compute same-date IDW (p=2) raster overlay clipped to station convex hull and boundary."""
    suitable, reason, unique_pts = check_non_collinear_stations(active_df)
    if not suitable:
        return {
            "available": False,
            "reason": reason,
            "contributing_count": int(len(unique_pts)),
        }

    lats = unique_pts["latitude"].to_numpy(dtype=float)
    lons = unique_pts["longitude"].to_numpy(dtype=float)
    depths = unique_pts["gw_level_mbgl"].to_numpy(dtype=float)

    hull_poly = MultiPoint(list(zip(lons, lats))).convex_hull
    clip_geom = hull_poly
    clipped_to_taluka = False

    if clip_to_boundary and boundary_geojson and boundary_geojson.get("features"):
        try:
            b_shape = shape(boundary_geojson["features"][0]["geometry"])
            intersected = hull_poly.intersection(b_shape)
            if not intersected.is_empty and intersected.area > 0:
                clip_geom = intersected
                clipped_to_taluka = True
        except Exception:
            pass

    lon_min, lat_min, lon_max, lat_max = clip_geom.bounds
    if lon_max <= lon_min or lat_max <= lat_min:
        return {
            "available": False,
            "reason": "Clipped interpolation polygon has zero spatial area.",
            "contributing_count": int(len(unique_pts)),
        }

    lon_vec = np.linspace(lon_min, lon_max, grid_size)
    # Descending latitude so row 0 of the PNG corresponds to top (lat_max) in Leaflet imageOverlay
    lat_vec = np.linspace(lat_max, lat_min, grid_size)
    lon_grid, lat_grid = np.meshgrid(lon_vec, lat_vec)

    inside_mask = contains_xy(clip_geom, lon_grid, lat_grid)
    if not np.any(inside_mask):
        return {
            "available": False,
            "reason": "No grid cells fall inside the clipped convex hull.",
            "contributing_count": int(len(unique_pts)),
        }

    in_lats = lat_grid[inside_mask]
    in_lons = lon_grid[inside_mask]
    dists_m = _haversine_distances_m(in_lats, in_lons, lats, lons)

    # Handle exact zero-distance (<= 1 mm) matches cleanly without division by zero
    zero_hits = dists_m <= 1e-3
    has_zero = np.any(zero_hits, axis=1)
    safe_dists = np.where(dists_m <= 1e-3, 1.0, dists_m)
    weights = 1.0 / (safe_dists ** power)
    idw_vals = np.sum(weights * depths[None, :], axis=1) / np.sum(weights, axis=1)
    if np.any(has_zero):
        first_match_idx = np.argmax(zero_hits[has_zero], axis=1)
        idw_vals[has_zero] = depths[first_match_idx]

    z_matrix = np.full(lon_grid.shape, np.nan, dtype=float)
    z_matrix[inside_mask] = idw_vals

    vmin = float(np.min(depths))
    vmax = float(np.max(depths))
    rgba = _colorize_depth_grid(z_matrix, inside_mask, vmin=vmin, vmax=vmax)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    clip_gj = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": mapping(clip_geom)}],
    }

    return {
        "available": True,
        "reason": "Interpolated within station convex hull.",
        "contributing_count": int(len(unique_pts)),
        "power": float(power),
        "vmin": round(vmin, 2),
        "vmax": round(vmax, 2),
        "clipped_to_taluka": clipped_to_taluka,
        "image_data_url": f"data:image/png;base64,{b64_png}",
        "image_bounds": [[float(lat_min), float(lon_min)], [float(lat_max), float(lon_max)]],
        "clip_geojson": clip_gj,
        "unique_points": unique_pts,
    }


def evaluate_idw_at_point(
    active_df: pd.DataFrame,
    target_lat: float,
    target_lon: float,
    power: float = 2.0,
) -> float | None:
    """Evaluate IDW (p=2) directly at a specific coordinate (used for exact station-value verification)."""
    suitable, _, unique_pts = check_non_collinear_stations(active_df)
    if not suitable:
        return None
    lats = unique_pts["latitude"].to_numpy(dtype=float)
    lons = unique_pts["longitude"].to_numpy(dtype=float)
    depths = unique_pts["gw_level_mbgl"].to_numpy(dtype=float)
    dists_m = _haversine_distances_m(np.array([target_lat]), np.array([target_lon]), lats, lons)[0]
    zero_idx = np.where(dists_m <= 1e-3)[0]
    if len(zero_idx) > 0:
        return float(depths[zero_idx[0]])
    weights = 1.0 / (dists_m ** power)
    return float(np.sum(weights * depths) / np.sum(weights))
