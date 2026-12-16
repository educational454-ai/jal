"""Professional 1–2 page Conservation Advisory PDF generator (English & Marathi)."""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF

from services.gemini_service import (
    MANDATORY_FIELD_VERIFICATION_STATEMENT,
    MARATHI_FIELD_VERIFICATION_STATEMENT,
)

FONT_LATIN_REG = Path("assets/fonts/NotoSans-Regular.ttf")
FONT_LATIN_BOLD = Path("assets/fonts/NotoSans-Bold.ttf")
FONT_DEVA_REG = Path("assets/fonts/NotoSansDevanagari-Regular.ttf")
FONT_DEVA_BOLD = Path("assets/fonts/NotoSansDevanagari-Bold.ttf")
WIN_NIRMALA = Path(r"C:\Windows\Fonts\Nirmala.ttc")
WIN_NIRMALA_BOLD = Path(r"C:\Windows\Fonts\NirmalaB.ttf")


def _fmt(val: Any, suffix: str = "", precision: int = 1) -> str:
    try:
        if val is None or pd.isna(val):
            return "Unavailable"
        return f"{float(val):.{precision}f}{suffix}"
    except (TypeError, ValueError):
        return "Unavailable"


def _configure_fonts(pdf: FPDF, is_mr: bool) -> tuple[str, bool]:
    """Load Noto Sans & Noto Sans Devanagari with HarfBuzz shaping for clean Marathi/English PDFs."""
    pdf.set_text_shaping(use_shaping_engine=True)

    has_latin = FONT_LATIN_REG.exists() and FONT_LATIN_BOLD.exists()
    has_deva = FONT_DEVA_REG.exists() and FONT_DEVA_BOLD.exists()

    if has_latin and has_deva:
        pdf.add_font("NotoSans", fname=str(FONT_LATIN_REG))
        pdf.add_font("NotoSans", style="B", fname=str(FONT_LATIN_BOLD))
        pdf.add_font("NotoDeva", fname=str(FONT_DEVA_REG))
        pdf.add_font("NotoDeva", style="B", fname=str(FONT_DEVA_BOLD))
        if is_mr:
            pdf.set_fallback_fonts(["NotoSans"])
            return "NotoDeva", True
        pdf.set_fallback_fonts(["NotoDeva"])
        return "NotoSans", True

    if WIN_NIRMALA.exists():
        pdf.add_font("Nirmala", fname=str(WIN_NIRMALA))
        bold_src = WIN_NIRMALA_BOLD if WIN_NIRMALA_BOLD.exists() else WIN_NIRMALA
        pdf.add_font("Nirmala", style="B", fname=str(bold_src))
        return "Nirmala", True

    return "Helvetica", False


def build_advisory_pdf_bytes(
    *,
    station_name: str,
    language: str,
    source_mode: str,
    context: dict[str, Any],
    assessment_summary: str,
    recommendations: list[dict[str, Any]],
) -> bytes:
    """Generate a compact 1–2 page executive PDF advisory report in English or Marathi."""
    is_mr = str(language).strip().lower().startswith("mar")
    t = context["telemetry"]
    clim = context["climate_and_rainfall"]
    terr = context["terrain"]
    soil = context["soil"]
    geo = context["geospatial"]
    fc = context["ml_forecast"]

    obs_depth = t.get("observed_depth_mbgl")
    obs_date = t.get("observation_date", "Unknown")
    station_id = geo.get("wris_station_code") or f"PUR-{station_name[:4].upper()}"
    today_str = datetime.date.today().strftime("%d %b %Y")

    obs_str = f"{obs_depth:.2f} m MBGL" if obs_depth is not None else "Unavailable"
    if fc.get("is_available"):
        pred_val = fc["predicted_next_depth_mbgl"]
        pred_str = f"{pred_val:.2f} m MBGL"
        range_str = f"{fc['lower_bound_mbgl']:.2f} - {fc['upper_bound_mbgl']:.2f} m"
        delta = (pred_val - obs_depth) if obs_depth is not None else None
        if delta is not None and abs(delta) > 0.05:
            if is_mr:
                chg_str = f"{abs(delta):.2f} मी. {'उथळ (अंदाज)' if delta < 0 else 'खोल (अंदाज)'}"
            else:
                chg_str = f"{abs(delta):.2f} m {'shallower (est.)' if delta < 0 else 'deeper (est.)'}"
        else:
            chg_str = "0.00 m"
    else:
        pred_str = "अपात्र (<10 नोंदी)" if is_mr else "Ineligible (<10 records)"
        range_str = "—"
        chg_str = "—"

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.set_margins(14, 12, 14)
    font_family, has_bold = _configure_fonts(pdf, is_mr)
    b_style = "B" if has_bold else ""

    pdf.add_page()

    # 1. Header Brand Band
    pdf.set_fill_color(18, 61, 70)
    pdf.rect(0, 0, 210, 26, style="F")
    pdf.set_xy(14, 5.5)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, style=b_style, size=14)
    title_txt = (
        f"BhujalDrishti · संवर्धन सल्ला ({station_name})"
        if is_mr
        else f"BhujalDrishti · Conservation Advisory ({station_name})"
    )
    pdf.cell(0, 7, title_txt, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, size=9)
    pdf.set_text_color(210, 236, 232)
    meta_line = (
        f"स्थानक ID: {station_id} | निर्मिती: {today_str} | शेवटची नोंद: {obs_date} | पद्धत: {source_mode} (Marathi)"
        if is_mr
        else f"Station ID: {station_id} | Generated: {today_str} | Last Observation: {obs_date} | Method: {source_mode} (English)"
    )
    pdf.cell(0, 5.5, meta_line, new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(31)
    pdf.set_text_color(24, 42, 48)

    # 2. Compact 4-Metric Summary Box
    pdf.set_fill_color(244, 247, 246)
    pdf.set_draw_color(205, 222, 218)
    box_y = pdf.get_y()
    pdf.rect(14, box_y, 182, 18, style="DF")

    labels = (
        ["शेवटची पातळी", "अंदाजित पातळी", "अपेक्षित बदल", "अंदाजित श्रेणी"]
        if is_mr
        else ["Last Measured Depth", "Predicted Next Depth", "Expected Change", "Estimated Range (q10-q90)"]
    )
    vals = [obs_str, pred_str, chg_str, range_str]
    col_w = 182 / 4.0
    for i, (lbl, val) in enumerate(zip(labels, vals)):
        x0 = 16 + i * col_w
        pdf.set_xy(x0, box_y + 2.5)
        pdf.set_font(font_family, size=7.5)
        pdf.set_text_color(85, 105, 110)
        pdf.cell(col_w - 3, 4.5, lbl)
        pdf.set_xy(x0, box_y + 8)
        pdf.set_font(font_family, style=b_style, size=9.5)
        pdf.set_text_color(18, 61, 70)
        pdf.cell(col_w - 3, 6, str(val))

    pdf.set_xy(pdf.l_margin, box_y + 22)

    # 3. Station Assessment
    pdf.set_font(font_family, style=b_style, size=10.5)
    pdf.set_text_color(19, 135, 127)
    pdf.cell(pdf.epw, 6, "स्थानक आढावा" if is_mr else "Station Assessment", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, size=9.2)
    pdf.set_text_color(30, 45, 50)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 5.2, assessment_summary, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2.5)

    # 4. Local Environmental Conditions (distinguishing measurements vs satellite estimates)
    pdf.set_font(font_family, style=b_style, size=10.5)
    pdf.set_text_color(19, 135, 127)
    pdf.cell(
        pdf.epw,
        6,
        "स्थानिक परिस्थिती (उपग्रह व ऐतिहासिक नोंदी)" if is_mr else "Local Conditions (Measurements vs. Satellite/Gridded Estimates)",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font(font_family, size=8.8)
    pdf.set_text_color(45, 60, 65)
    cond_lines = (
        [
            f"• माती (SoilGrids २५० मी. अंदाज): चिकणमाती {_fmt(soil.get('clay_0_30_pct'), '%')} | वाळू {_fmt(soil.get('sand_0_30_pct'), '%')} | खडक {_fmt(soil.get('cfvo_0_30_pct'), '%')}",
            f"• उतार व उंची (SRTM उपग्रह): उंची {_fmt(terr.get('elevation_m'), ' मी.', 0)} | उतार {_fmt(terr.get('slope_deg'), '°', 2)}",
            f"• जमीन वापर (ESA WorldCover २०२१): {geo.get('worldcover_dominant_110m') or 'Unavailable'} | विहीर (CGWB): {geo.get('wris_well_type') or 'N/A'} ({_fmt(geo.get('wris_well_depth_m'), ' मी.')})",
            f"• अलीकडील पाऊस (IMD ग्रिड): ९० दिवस {_fmt(clim.get('rain_90d_mm'), ' मि.मी.')} | ३६५ दिवस {_fmt(clim.get('rain_365d_mm'), ' मि.मी.', 0)}",
        ]
        if is_mr
        else [
            f"- Topsoil (ISRIC SoilGrids 250 m gridded estimate): Clay {_fmt(soil.get('clay_0_30_pct'), '%')} | Sand {_fmt(soil.get('sand_0_30_pct'), '%')} | Coarse {_fmt(soil.get('cfvo_0_30_pct'), '%')}",
            f"- Terrain (DEM / SRTM estimate): Elevation {_fmt(terr.get('elevation_m'), ' m', 0)} | Slope {_fmt(terr.get('slope_deg'), ' deg', 2)}",
            f"- Land Cover (ESA WorldCover 2021): {geo.get('worldcover_dominant_110m') or 'Unavailable'} | CGWB Well: {geo.get('wris_well_type') or 'Historical well'} ({_fmt(geo.get('wris_well_depth_m'), ' m depth')})",
            f"- Recent Rainfall (IMD 0.25 deg grid): 90d {_fmt(clim.get('rain_90d_mm'), ' mm')} | 365d {_fmt(clim.get('rain_365d_mm'), ' mm', 0)}",
        ]
    )
    for line in cond_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.8, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 5. Station-Specific Recommendations (3–4 items)
    pdf.set_font(font_family, style=b_style, size=10.5)
    pdf.set_text_color(19, 135, 127)
    pdf.cell(pdf.epw, 6, "शिफारस केलेली पावले" if is_mr else "Recommended Actions", new_x="LMARGIN", new_y="NEXT")

    lbl_do = "काय करावे:" if is_mr else "What to do:"
    lbl_why = "येथेच का:" if is_mr else "Why here:"
    lbl_chk = "प्रथम काय तपासावे:" if is_mr else "What to check first:"

    for idx, rec in enumerate(recommendations[:4], start=1):
        pdf.set_font(font_family, style=b_style, size=9.8)
        pdf.set_text_color(18, 61, 70)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.2, f"{idx}. {rec.get('title', 'Action')}", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font(font_family, size=8.8)
        pdf.set_text_color(30, 40, 45)
        what_txt = rec.get("what_to_do") or rec.get("description") or ""
        why_txt = rec.get("why_here") or rec.get("hydrogeological_rationale") or ""
        chk_txt = rec.get("what_to_check_first") or rec.get("preconditions_and_feasibility") or ""

        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.7, f"   {lbl_do} {what_txt}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.7, f"   {lbl_why} {why_txt}", new_x="LMARGIN", new_y="NEXT")
        if chk_txt:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 4.7, f"   {lbl_chk} {chk_txt}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.8)

    # 6. Supporting Sources & Concise Disclaimer
    pdf.set_font(font_family, style=b_style, size=9.5)
    pdf.set_text_color(19, 135, 127)
    pdf.cell(pdf.epw, 5.5, "माहितीचे स्रोत व मर्यादा" if is_mr else "Data Sources & Scientific Disclaimer", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, size=8.2)
    pdf.set_text_color(70, 85, 90)
    src_line = (
        "डेटा स्रोत: CGWB व India-WRIS (१९९६–२०२३ नोंदी), IMD पर्जन्य, Copernicus ERA5-Land, ISRIC SoilGrids २.०, SRTM DEM, आणि ESA WorldCover २०२१."
        if is_mr
        else "Data sources: CGWB & India-WRIS (1996-2023 records), IMD Rainfall, Copernicus ERA5-Land, ISRIC SoilGrids v2.0, SRTM DEM, ESA WorldCover 2021."
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 4.3, src_line, new_x="LMARGIN", new_y="NEXT")

    disc_txt = MARATHI_FIELD_VERIFICATION_STATEMENT if is_mr else MANDATORY_FIELD_VERIFICATION_STATEMENT
    pdf.ln(1)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 4.3, f"{'महत्त्वाची सूचना:' if is_mr else 'Disclaimer:'} {disc_txt}", new_x="LMARGIN", new_y="NEXT")

    raw_bytes = pdf.output()
    return bytes(raw_bytes)
