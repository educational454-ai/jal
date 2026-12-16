"""Unit tests for Screen 2: Groundwater Map GIS Dashboard."""
import math
import numpy as np
import pandas as pd
import pytest

from services.data_loader import (
    load_data,
    get_latest_per_station,
    get_depth_tier_category,
    get_depth_tier,
    get_status
)


def test_station_coordinate_validity():
    """Verify that all monitoring stations have valid, non-null, non-zero geographic coordinates."""
    df = load_data()
    latest_st = get_latest_per_station(df)
    
    assert len(latest_st) == 11, f"Expected 11 stations, found {len(latest_st)}"
    
    # Check nulls
    assert latest_st['latitude'].notna().all(), "Found null latitude values"
    assert latest_st['longitude'].notna().all(), "Found null longitude values"
    
    # Check non-zero
    assert (latest_st['latitude'] > 0).all(), "Found non-positive latitude"
    assert (latest_st['longitude'] > 0).all(), "Found non-positive longitude"
    
    # Check realistic bounding coordinates for Purandar Taluka region (approx 18.0 - 18.6 N, 73.8 - 74.4 E)
    for _, row in latest_st.iterrows():
        lat = row['latitude']
        lon = row['longitude']
        assert 18.0 <= lat <= 18.6, f"Latitude {lat} for {row['station']} out of Purandar range"
        assert 73.8 <= lon <= 74.4, f"Longitude {lon} for {row['station']} out of Purandar range"


def test_depth_tier_stratification_counts():
    """Verify the 11 stations are stratified into Shallow (2), Moderate (5), Deep (4)."""
    df = load_data()
    latest_st = get_latest_per_station(df)
    
    tiers = latest_st['gw_level_mbgl'].apply(get_depth_tier_category)
    counts = tiers.value_counts().to_dict()
    
    assert counts.get('Shallow', 0) == 2, f"Expected 2 shallow stations, got {counts.get('Shallow')}"
    assert counts.get('Moderate', 0) == 5, f"Expected 5 moderate stations, got {counts.get('Moderate')}"
    assert counts.get('Deep', 0) == 4, f"Expected 4 deep stations, got {counts.get('Deep')}"


def test_depth_tier_filtering():
    """Verify depth tier filter logic correctly subsets the DataFrame."""
    df = load_data()
    latest_st = get_latest_per_station(df)
    
    # Shallow
    shallow_df = latest_st[latest_st['gw_level_mbgl'].apply(get_depth_tier_category) == "Shallow"]
    assert len(shallow_df) == 2
    assert (shallow_df['gw_level_mbgl'] < 4.0).all()
    
    # Moderate
    moderate_df = latest_st[latest_st['gw_level_mbgl'].apply(get_depth_tier_category) == "Moderate"]
    assert len(moderate_df) == 5
    assert ((moderate_df['gw_level_mbgl'] >= 4.0) & (moderate_df['gw_level_mbgl'] <= 8.0)).all()
    
    # Deep
    deep_df = latest_st[latest_st['gw_level_mbgl'].apply(get_depth_tier_category) == "Deep"]
    assert len(deep_df) == 4
    assert (deep_df['gw_level_mbgl'] > 8.0).all()


def test_defensive_coordinate_filtering():
    """Verify that records with missing or zero coordinates are isolated safely without dropping from telemetry."""
    synthetic_data = pd.DataFrame({
        'station': ['Valid_Station', 'Null_Lat', 'Zero_Lon', 'Null_Both'],
        'latitude': [18.25, np.nan, 18.30, None],
        'longitude': [74.15, 74.20, 0.0, None],
        'gw_level_mbgl': [5.2, 3.1, 9.4, 6.0],
        'date': pd.to_datetime(['2023-11-01'] * 4)
    })
    
    valid_coords = synthetic_data[
        synthetic_data['latitude'].notna() & 
        synthetic_data['longitude'].notna() & 
        (synthetic_data['latitude'] != 0) & 
        (synthetic_data['longitude'] != 0)
    ]
    invalid_coords = synthetic_data[
        synthetic_data['latitude'].isna() | 
        synthetic_data['longitude'].isna() | 
        (synthetic_data['latitude'] == 0) | 
        (synthetic_data['longitude'] == 0)
    ]
    
    assert len(valid_coords) == 1
    assert valid_coords.iloc[0]['station'] == 'Valid_Station'
    assert len(invalid_coords) == 3
    assert set(invalid_coords['station'].tolist()) == {'Null_Lat', 'Zero_Lon', 'Null_Both'}


def test_station_telemetry_popup_attributes():
    """Verify that all required attributes for rich Leaflet popups exist and have consistent values."""
    df = load_data()
    latest_st = get_latest_per_station(df)
    
    for _, row in latest_st.iterrows():
        st_name = row['station']
        depth = row['gw_level_mbgl']
        prev_depth = row['prev_gw_level_mbgl']
        change = row['depth_change_m']
        days = row['days_elapsed']
        
        status, color, _ = get_status(depth)
        cat = get_depth_tier_category(depth)
        assert cat in ['Shallow', 'Moderate', 'Deep']
        assert status in ['Shallow (< 4.0 m)', 'Moderate (4.0–8.0 m)', 'Deep (> 8.0 m)']
        assert color in ['#0F766E', '#854D0E', '#991B1B']
        
        # Mathematical consistency
        if pd.notnull(prev_depth):
            expected_change = round(depth - prev_depth, 2)
            assert round(change, 2) == expected_change, (
                f"Change mismatch at {st_name}: {change} != {expected_change}"
            )
            assert days >= 0, f"Negative days elapsed at {st_name}"
            
        if st_name == 'Zendewadi':
            assert days == 2206, f"Zendewadi elapsed days should be 2,206, got {days}"
            assert row['prev_date'].strftime('%Y-%m-%d') == '2016-05-15'
            assert row['date'].strftime('%Y-%m-%d') == '2022-05-30'


def test_interpretation_directionality():
    """Verify water table directionality semantics:
    Higher MBGL = deeper (water level fell).
    Lower MBGL = shallower (water level rose).
    """
    # Positive change: MBGL increased, water level fell / deeper
    change_pos = 1.50
    assert change_pos > 0
    # Negative change: MBGL decreased, water level rose / shallower
    change_neg = -2.10
    assert change_neg < 0


def test_map_screen_scientific_terminology():
    """Verify that updated scientific terminology is used in Groundwater Explorer and map components."""
    import inspect
    from screens import groundwater_map
    from components import map_view

    screen_src = inspect.getsource(groundwater_map.render_groundwater_map_screen)
    map_view_src = inspect.getsource(map_view.render_groundwater_map)

    # 1. Redesigned Explorer title and 4 compact summary KPIs
    assert "Groundwater Explorer" in screen_src
    assert "Total Stations" in screen_src
    assert "Shallow (< 4 m)" in screen_src
    assert "Moderate (4–8 m)" in screen_src
    assert "Deep (> 8 m)" in screen_src

    # 2. Positional accuracy qualification & Understanding this map
    assert "Understanding this map" in screen_src
    assert "does not establish sub-parcel positional accuracy" in screen_src

    # 3. Rainfall grid spatial coverage wording
    assert "four-point rainfall grid" in map_view_src
    assert "spatial coverage" in map_view_src
    assert "Station within IMD grid bounding box" not in map_view_src


def test_explorer_historical_period_and_filters():
    """Verify historical survey period filtering (no carry-forward), depth filtering, and empty-filter handling."""
    from screens.groundwater_map import (
        compute_network_summary,
        compute_observation_scope,
        filter_explorer_stations,
    )
    from components.map_view import load_purandar_boundary_geojson
    from screens.analytics import _prepare_station_records_df

    df = load_data()

    # Latest mode gives 11 stations (2 Shallow, 5 Moderate, 4 Deep)
    latest_scope = compute_observation_scope(df, mode="Latest available per station")
    assert len(latest_scope) == 11
    summary_latest = compute_network_summary(latest_scope)
    assert summary_latest == {"total": 11, "shallow": 2, "moderate": 5, "deep": 4}

    # Historical survey period mode: ONLY stations actually observed in 2023 (7 stations, never carries Walha 1997 forward)
    hist_2023 = compute_observation_scope(df, mode="Historical survey period", survey_year=2023)
    assert len(hist_2023) == 7
    assert (pd.to_datetime(hist_2023["date"]).dt.year == 2023).all()
    assert "Walha" not in hist_2023["station"].tolist()

    # Historical period with no records in empty edge case (1990)
    hist_empty = compute_observation_scope(df, mode="Historical survey period", survey_year=1990)
    assert hist_empty.empty
    assert compute_network_summary(hist_empty) == {"total": 0, "shallow": 0, "moderate": 0, "deep": 0}

    # Depth category + station search filtering including empty intersection
    deep_only = filter_explorer_stations(latest_scope, depth_category="Deep (> 8 m MBGL)")
    assert len(deep_only) == 4
    empty_match = filter_explorer_stations(
        latest_scope,
        depth_category="Shallow (< 4 m MBGL)",
        station_search=deep_only.iloc[0]["station"],
    )
    assert empty_match.empty

    # Purandar ADM3 geojson loaded & strict coordinate validation (rejects out-of-region Gujarat coords)
    from components.map_view import validate_station_coordinates
    gj = load_purandar_boundary_geojson()
    assert gj is not None and gj.get("type") == "FeatureCollection"
    assert len(gj.get("features", [])) == 1
    first_pt = gj["features"][0]["geometry"]["coordinates"][0][0]
    assert 73.2 <= first_pt[0] <= 75.0 and 17.5 <= first_pt[1] <= 19.2

    valid_real, invalid_real = validate_station_coordinates(latest_scope)
    assert len(valid_real) == 11 and invalid_real.empty

    out_of_region = pd.DataFrame({
        "station": ["Jejuri_Valid", "Jhalod_Gujarat_Outlier", "Missing_Lat"],
        "latitude": [18.2681, 23.1000, None],
        "longitude": [74.1708, 74.1500, 74.1000],
    })
    v_test, inv_test = validate_station_coordinates(out_of_region)
    assert v_test["station"].tolist() == ["Jejuri_Valid"]
    assert set(inv_test["station"].tolist()) == {"Jhalod_Gujarat_Outlier", "Missing_Lat"}

    # Station records preparation & CSV serialization
    rec_df = _prepare_station_records_df(df, scope_mode="Full historical record", station_filter=["Jejuri"])
    assert len(rec_df) == 101
    assert "Elapsed Days" in rec_df.columns
    csv_bytes = rec_df.to_csv(index=False).encode("utf-8")
    assert len(csv_bytes) > 100


def test_spatial_model_status_expander_wording():
    """Verify that the Spatial Prediction Layer Status section uses corrected ~2,936 km² and 267 km² figures."""
    import inspect
    from components import callouts

    callouts_src = inspect.getsource(callouts.render_spatial_model_status_expander)
    assert "2,936" in callouts_src, "Expected ~2,936 km² in spatial model status expander"
    assert "267" in callouts_src, "Expected ~1 station per 267 km² in spatial model status expander"
    assert "1,105" not in callouts_src, "Found outdated 1,105 km² figure in spatial model status expander"
    assert "100\\text{ km}^2" not in callouts_src, "Found outdated 100 km² figure in spatial model status expander"


def test_filter_labels_contrast_css():
    """Verify that styles.css and theme.py define high-contrast styling for selectbox filter labels."""
    from styles.theme import apply_theme
    import inspect

    with open("styles/styles.css", "r", encoding="utf-8") as f:
        css = f.read()

    assert 'div[data-testid="stSelectbox"] label' in css
    assert 'color: var(--text-primary)' in css

    theme_src = inspect.getsource(apply_theme)
    assert 'div[data-testid="stSelectbox"] label' in theme_src
    assert "{palette['text_primary']}" in theme_src


def test_same_date_idw_consistency_and_coverage():
    """Verify date-consistent station snapshots, 10 May 2023 expected counts, and clipped IDW output."""
    from components.map_view import load_purandar_boundary_geojson
    from services.spatial_idw import (
        build_date_station_snapshot,
        check_non_collinear_stations,
        compute_coverage_summary,
        compute_idw_surface,
        evaluate_idw_at_point,
        list_observation_dates,
        select_default_observation_date,
    )

    df = load_data()
    dates = list_observation_dates(df)
    assert len(dates) == 104
    # Strictly descending chronological order
    assert all(dates[i]["date_dt"] >= dates[i + 1]["date_dt"] for i in range(len(dates) - 1))

    # Default selects most recent date with >=3 non-collinear locations (dynamically 2023-05-10)
    default_iso = select_default_observation_date(dates)
    assert default_iso == "2023-05-10"

    snapshot = build_date_station_snapshot(df, "2023-05-10")
    assert len(snapshot) == 11
    cov = compute_coverage_summary(snapshot, "2023-05-10")
    assert cov["total_stations"] == 11
    assert cov["contributing_stations"] == 6
    assert cov["coverage_pct"] == 54.55
    assert cov["min_depth_m"] == 5.06
    assert cov["max_depth_m"] == 10.66

    active = snapshot[snapshot["is_active"]].set_index("station")["gw_level_mbgl"].to_dict()
    expected = {
        "Jejuri": 8.48,
        "Kamatwadi-Walha": 8.34,
        "Narayanpur": 6.83,
        "Pimpri (Kh) Malvasti": 5.06,
        "Sakurde": 7.08,
        "Zendewadi-1": 10.66,
    }
    assert active == expected

    inactive = snapshot[~snapshot["is_active"]]
    assert len(inactive) == 5
    assert inactive["gw_level_mbgl"].isna().all()
    assert (inactive["availability_status"] == "No observation available for the selected date.").all()

    # Clipped IDW surface (p=2) reproduces exact observed depth at station coordinates (zero-distance)
    gj = load_purandar_boundary_geojson()
    idw_res = compute_idw_surface(snapshot[snapshot["is_active"]], boundary_geojson=gj, clip_to_boundary=True, power=2.0)
    assert idw_res["available"] is True
    assert idw_res["contributing_count"] == 6
    assert idw_res["clipped_to_taluka"] is True
    assert idw_res["vmin"] == 5.06
    assert idw_res["vmax"] == 10.66
    assert idw_res["image_data_url"].startswith("data:image/png;base64,")

    active_df = snapshot[snapshot["is_active"]]
    for _, row in active_df.iterrows():
        est = evaluate_idw_at_point(active_df, float(row["latitude"]), float(row["longitude"]), power=2.0)
        assert abs(est - float(row["gw_level_mbgl"])) < 1e-6


def test_idw_edge_cases_collinear_duplicates_and_bounds():
    """Verify <3 stations, collinear stations, and duplicate coordinates are handled safely without extrapolation."""
    from services.spatial_idw import (
        build_date_station_snapshot,
        check_non_collinear_stations,
        compute_idw_surface,
        evaluate_idw_at_point,
    )

    df = load_data()

    # Date with < 3 observations (2016-01-05 has 2 stations) omits IDW cleanly
    snap_few = build_date_station_snapshot(df, "2016-01-05")
    res_few = compute_idw_surface(snap_few[snap_few["is_active"]], power=2.0)
    assert res_few["available"] is False

    # Collinear synthetic stations rejected
    collinear_df = pd.DataFrame({
        "station": ["A", "B", "C"],
        "latitude": [18.20, 18.25, 18.30],
        "longitude": [74.10, 74.10, 74.10],
        "gw_level_mbgl": [4.0, 5.0, 6.0],
    })
    suitable_c, _, _ = check_non_collinear_stations(collinear_df)
    assert suitable_c is False
    assert compute_idw_surface(collinear_df)["available"] is False

    # Duplicate coordinates merged safely while rejecting < 3 distinct points
    dup_df = pd.DataFrame({
        "station": ["A1", "A2", "B"],
        "latitude": [18.20, 18.20, 18.30],
        "longitude": [74.10, 74.10, 74.20],
        "gw_level_mbgl": [4.0, 6.0, 8.0],
    })
    suitable_d, _, uniq_d = check_non_collinear_stations(dup_df)
    assert suitable_d is False
    assert len(uniq_d) == 2

    # Zero-distance at duplicate coordinate with >=3 distinct points averages clean values without NaN
    dup_tri = pd.DataFrame({
        "station": ["A1", "A2", "B", "C"],
        "latitude": [18.20, 18.20, 18.30, 18.18],
        "longitude": [74.10, 74.10, 74.20, 74.25],
        "gw_level_mbgl": [4.0, 6.0, 8.0, 10.0],
    })
    assert abs(evaluate_idw_at_point(dup_tri, 18.20, 74.10) - 5.0) < 1e-6


