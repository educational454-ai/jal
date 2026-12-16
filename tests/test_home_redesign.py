"""Tests for the redesigned Home page, source manifest, depth explorer, and analytics relocation."""
import inspect
from pathlib import Path

from components.depth_explorer import _depth_category_style
from components.home_sections import (
    compute_research_glance_metrics,
    load_local_image_meta,
    load_source_manifest,
)
from components.sidebar import VALID_SCREENS
from screens import analytics, groundwater_map, home
from services.data_loader import load_data


def test_source_manifest_and_local_assets_exist():
    """Verify every image and SDG icon in source_manifest.json exists locally with licensing metadata."""
    manifest = load_source_manifest()
    images = manifest.get("images", [])
    facts = manifest.get("facts", [])
    sdgs = manifest.get("sdgs", [])

    assert len(images) >= 8
    assert len(facts) == 2
    assert [s["goal_number"] for s in sdgs] == [6, 13, 2]

    image_ids = set()
    for img in images:
        assert img.get("title")
        assert img.get("source_organization")
        assert img.get("original_url", "").startswith("https://")
        assert img.get("license")
        assert Path(img["local_path"]).exists(), f"Missing asset: {img['local_path']}"
        meta = load_local_image_meta(img["local_path"])
        assert meta["uri"].startswith("data:image/")
        assert meta["width"] > 0 and meta["height"] > 0
        image_ids.add(img["id"])

    for fact in facts:
        assert fact["image_id"] in image_ids
        assert fact.get("publication_url", "").startswith("https://")
        assert fact.get("publication_year")


def test_research_glance_metrics_dynamic():
    """Verify Research at a Glance metrics compute dynamically from the dataset."""
    df = load_data()
    metrics = compute_research_glance_metrics(df)
    by_label = {m["label"]: m["value"] for m in metrics}

    assert by_label["Monitoring Stations"] == "11"
    assert by_label["Historical Observations"] == "680"
    assert by_label["Study Period"] == "1996–2023"
    assert by_label["Forecast-Ready Stations"] == "9"


def test_depth_explorer_categories():
    """Verify depth explorer physical category bands match teal, amber, and muted red specs."""
    label_s, color_s, _ = _depth_category_style(2.5)
    assert "Shallow" in label_s and color_s == "#13877F"

    label_m, color_m, _ = _depth_category_style(5.5)
    assert "Moderate" in label_m and color_m == "#D9A044"

    label_d, color_d, _ = _depth_category_style(10.0)
    assert "Deep" in label_d and color_d == "#D75C5C"


def test_navigation_rename_and_analytics_relocation():
    """Verify navigation uses Home/Forecast and Groundwater Map integrates Groundwater Analytics."""
    assert VALID_SCREENS == ["Home", "Groundwater Map", "Forecast", "Decision Support"]

    map_src = inspect.getsource(groundwater_map.render_groundwater_map_screen)
    assert "render_groundwater_analytics_section" in map_src

    analytics_src = inspect.getsource(analytics.render_groundwater_analytics_section)
    for fn_name in [
        "render_plotly_historical_trends",
        "render_seasonal_analysis_content",
        "render_rainfall_relationship_content",
        "_prepare_station_records_df",
        "download_button",
    ]:
        assert fn_name in analytics_src

    home_src = inspect.getsource(home.render_home_screen)
    assert "render_hero_section" in home_src
    assert "render_depth_explorer" in home_src
    assert "render_sdg_section" in home_src
    assert home_src.index("render_sdg_section") < home_src.index("render_research_at_a_glance")
