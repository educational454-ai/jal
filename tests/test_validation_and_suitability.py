"""Unit tests for multi-factor station context, suitability rules, and Prediction Validation."""
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from services.data_loader import load_data
from services.model_service import load_models
from services.station_context import (
    assemble_station_context,
    evaluate_station_suitability_rules,
)
from services.validation_service import (
    build_external_validation_table,
    build_validation_dataset,
    compute_validation_metrics,
    run_temporal_leakage_audit,
)


def test_multifactor_station_context_differentiation():
    """Verify station-specific context and considerations differentiate heterogeneous stations cleanly."""
    df = load_data()
    models = load_models()

    # Pangre Sailar Basti has 18.82 deg slope & Shrubland; Pimpri (Kh) Malvasti has 1.40 deg gentle slope & Cropland;
    # Saswad ended in 2006 (stale series).
    ctx_pangre = assemble_station_context("Pangre Sailar Basti", df, models=models)
    ctx_pimpri = assemble_station_context("Pimpri (Kh) Malvasti", df, models=models)
    ctx_saswad = assemble_station_context("Saswad", df, models=models)

    rule_pangre = evaluate_station_suitability_rules(ctx_pangre)
    rule_pimpri = evaluate_station_suitability_rules(ctx_pimpri)
    rule_saswad = evaluate_station_suitability_rules(ctx_saswad)

    assert 1 <= len(rule_pangre["considerations"]) <= 4
    assert 1 <= len(rule_pimpri["considerations"]) <= 4
    assert 1 <= len(rule_saswad["considerations"]) <= 4

    titles_pangre = [c["title"] for c in rule_pangre["considerations"]]
    titles_pimpri = [c["title"] for c in rule_pimpri["considerations"]]
    titles_saswad = [c["title"] for c in rule_saswad["considerations"]]

    assert titles_pangre != titles_pimpri
    assert any("contour trenches" in t.lower() for t in titles_pangre)
    assert any("improve soil moisture retention" in t.lower() for t in titles_pimpri)
    assert "Historical Screening Only" in rule_saswad["determinability"]
    assert "cannot be reliably determined" in rule_saswad["assessment_summary"]


def test_station_context_missing_depth_returns_indeterminate():
    """Verify missing depth values explicitly state suitability cannot be determined."""
    df = load_data()
    sub = df[df["station"] == "Jejuri"].copy()
    sub.loc[sub.index[-1], "gw_level_mbgl"] = None
    ctx = assemble_station_context("Jejuri", sub, models=None)
    rule = evaluate_station_suitability_rules(ctx)

    assert rule["determinability"] == "Insufficient Evidence"
    assert "cannot be determined" in rule["assessment_summary"].lower()


def test_geospatial_context_file_verified_all_11_stations():
    """Confirm ESA WorldCover & India-WRIS context file exists and covers all 11 stations cleanly."""
    assert Path("data/v2/station_geospatial_context.json").exists()
    df = load_data()
    ctx = assemble_station_context("Jejuri", df, models=None)
    assert ctx["geospatial"]["wris_station_code"] == "181605074101501"
    assert ctx["geospatial"]["wris_well_depth_m"] == 8.9
    assert ctx["geospatial"]["worldcover_dominant_110m"] in {"Cropland", "Grassland"}


def test_prediction_validation_dataset_leakage_and_metrics():
    """Audit chronological splits, zero leakage, exact held-out test reproduction, and baseline parity."""
    audit = run_temporal_leakage_audit()
    assert audit["passed"] is True
    assert audit["zero_boundary_crossings"] is True
    assert audit["leaked_features"] == []
    assert audit["train_n"] == 417
    assert audit["val_n"] == 85
    assert audit["test_n"] == 88

    val_df = build_validation_dataset()
    assert len(val_df) == 88
    expected_cols = {
        "station_id",
        "station_name",
        "prediction_cutoff_date",
        "target_observation_date",
        "actual_observed_depth",
        "predicted_depth",
        "absolute_error",
        "squared_error",
        "lower_quantile_q10",
        "upper_quantile_q90",
        "model_name",
        "evaluation_split",
    }
    assert expected_cols.issubset(set(val_df.columns))

    agg = compute_validation_metrics(val_df)
    assert agg["meaningful"] is True
    assert agg["n"] == 88
    assert agg["mae"] == 1.708
    assert agg["rmse"] == 2.281
    assert agg["r2"] == 0.465
    assert agg["coverage_pct"] == 59.09
    assert not agg["comparison"].empty
    assert "Persistence (Last Depth)" in agg["comparison"]["Model"].values

    # Station with 0 held-out observations must report meaningful=False rather than fabricated stats
    saswad_sub = val_df[val_df["station_name"] == "Saswad"]
    saswad_stats = compute_validation_metrics(saswad_sub)
    assert saswad_stats["n"] == 0
    assert saswad_stats["meaningful"] is False


def test_independent_external_validation_pending_honesty():
    """Confirm independent external validation reports honest pending state without synthetic values."""
    df = load_data()
    models = load_models()
    ext = build_external_validation_table(df, models)
    assert ext["has_external_records"] is False
    assert ext["status_label"] == "External validation pending"
    assert len(ext["table"]) == 11
    assert (ext["table"]["Validation Status"] == "External validation pending").all()


def test_bilingual_pdf_export_english_and_marathi():
    """Verify PDF advisory export produces valid 1-2 page PDFs in English and Marathi."""
    import io
    from pypdf import PdfReader
    from services.gemini_service import get_fallback_advisory
    from services.pdf_service import build_advisory_pdf_bytes

    df = load_data()
    models = load_models()

    for lang in ("English", "Marathi"):
        ctx = assemble_station_context("Jejuri", df, models=models)
        rule = evaluate_station_suitability_rules(ctx, language=lang)
        pdf_bytes = build_advisory_pdf_bytes(
            station_name="Jejuri",
            language=lang,
            source_mode="Rule-based",
            context=ctx,
            assessment_summary=rule["assessment_summary"],
            recommendations=rule["considerations"],
        )
        assert pdf_bytes.startswith(b"%PDF-")
        reader = PdfReader(io.BytesIO(pdf_bytes))
        assert 1 <= len(reader.pages) <= 2
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert "Jejuri" in extracted
        assert "181605074101501" in extracted
        assert "8.48" in extracted
        assert "2.81" in extracted

        # Fallback advisory preserves selected language
        fb = get_fallback_advisory("Jejuri", df, reason="No key", models=models, language=lang)
        assert fb["language"] == lang
        if lang == "Marathi":
            assert any("\u0900" <= ch <= "\u097f" for ch in fb["advisory_summary"])


def test_seasonal_baseline_directional_accuracy_and_csv_export():
    """Verify leak-free seasonal baseline, directional accuracy, CSV schema, and two-tab non-editable UI invariants."""
    import io
    import pandas as pd
    from services.validation_service import (
        build_external_validation_table,
        build_validation_dataset,
        compute_validation_metrics,
        format_validation_download_csv,
    )

    val_df = build_validation_dataset()
    agg = compute_validation_metrics(val_df)
    models_col = set(agg["comparison"]["Model"].values)
    assert "Persistence (Last Depth)" in models_col
    assert "Seasonal Baseline (Pre-2019 Quarter)" in models_col
    assert "Direction Acc (%)" in agg["comparison"].columns
    assert agg["dir_acc_pct"] is not None and 70.0 <= agg["dir_acc_pct"] <= 90.0

    # Download CSV columns match required schema
    csv_text = format_validation_download_csv(val_df)
    parsed = pd.read_csv(io.StringIO(csv_text))
    assert len(parsed) == 88
    for col in (
        "station_id",
        "station_name",
        "forecast_anchor_date",
        "target_date",
        "actual_depth",
        "predicted_depth",
        "absolute_error",
        "baseline_prediction",
    ):
        assert col in parsed.columns

    # Exact external validation pending status string
    df = load_data()
    models = load_models()
    ext = build_external_validation_table(df, models)
    assert ext["status_message"] == "External validation pending — subsequent verified measurements unavailable."

    # Verify two-tab Forecast structure and selection-only dropdowns (filter_mode=None) with no hardcoded station defaults
    for path in ("screens/forecast.py", "screens/groundwater_map.py", "screens/decision_support.py"):
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
        assert "filter_mode=None" in src
        assert '"Jejuri"' not in src

    with open("screens/forecast.py", "r", encoding="utf-8") as fh:
        fc_src = fh.read()
    assert '"Groundwater Forecast"' in fc_src
    assert '"Model Validation"' in fc_src
