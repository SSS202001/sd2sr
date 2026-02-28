"""
PDF Report Generator — SD2SR+
Clean, minimal, white design. Easy to read, professional to share.
"""

from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import KeepTogether

from ingestion.quality import QualityReport
from insights.insight_objects import InsightObject
from predictive.forecaster import ForecastResult


# ── Colour palette ────────────────────────────────────────────────────────────
INK       = colors.HexColor("#1a1a1a")
INK_LIGHT = colors.HexColor("#555555")
INK_FAINT = colors.HexColor("#888888")
ACCENT    = colors.HexColor("#2563eb")
RULE      = colors.HexColor("#e2e8f0")
ROW_ALT   = colors.HexColor("#f8fafc")
ROW_HEAD  = colors.HexColor("#f1f5f9")
GREEN     = colors.HexColor("#16a34a")
ORANGE    = colors.HexColor("#d97706")
RED_C     = colors.HexColor("#dc2626")
WHITE     = colors.white

PAGE_W, PAGE_H = A4
MARGIN    = 2.0 * cm
CONTENT_W = PAGE_W - 2 * MARGIN


# ── Styles ────────────────────────────────────────────────────────────────────

def _S():
    return {
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=22,
                              textColor=ACCENT, spaceBefore=18, spaceAfter=4),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=16,
                              textColor=INK, spaceBefore=12, spaceAfter=3),
        "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=10, leading=14,
                              textColor=INK_LIGHT, spaceBefore=8, spaceAfter=2),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=15,
                                textColor=INK, spaceAfter=5),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, leading=12,
                                 textColor=INK_FAINT, spaceAfter=3),
        "rec": ParagraphStyle("rec", fontName="Helvetica-Oblique", fontSize=10, leading=14,
                               textColor=ACCENT, spaceAfter=3),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=10, leading=15,
                                  textColor=INK, leftIndent=12, spaceAfter=4),
        "cover_title": ParagraphStyle("cover_title", fontName="Helvetica-Bold", fontSize=32,
                                       leading=38, textColor=INK, spaceAfter=6),
        "cover_sub": ParagraphStyle("cover_sub", fontName="Helvetica", fontSize=13, leading=18,
                                     textColor=INK_LIGHT, spaceAfter=4),
        "cover_meta": ParagraphStyle("cover_meta", fontName="Helvetica", fontSize=10, leading=14,
                                      textColor=INK_FAINT, spaceAfter=3),
        "conf_high": ParagraphStyle("conf_high", fontName="Helvetica-Bold", fontSize=9,
                                     textColor=GREEN, spaceAfter=2),
        "conf_med":  ParagraphStyle("conf_med",  fontName="Helvetica-Bold", fontSize=9,
                                     textColor=ORANGE, spaceAfter=2),
        "conf_low":  ParagraphStyle("conf_low",  fontName="Helvetica-Bold", fontSize=9,
                                     textColor=RED_C, spaceAfter=2),
        "log": ParagraphStyle("log", fontName="Courier", fontSize=7.5, leading=11,
                               textColor=INK_FAINT, spaceAfter=3),
    }


# ── Page callbacks ────────────────────────────────────────────────────────────

def _on_cover(canvas, doc):
    canvas.saveState()
    # Blue bar at very top
    canvas.setFillColor(ACCENT)
    canvas.rect(0, PAGE_H - 0.5*cm, PAGE_W, 0.5*cm, fill=1, stroke=0)
    canvas.restoreState()


def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(INK_FAINT)
    # Header
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(MARGIN, PAGE_H - 1.5*cm, PAGE_W - MARGIN, PAGE_H - 1.5*cm)
    canvas.drawString(MARGIN, PAGE_H - 1.25*cm, "SD2SR+  ·  Social Data Strategy Report")
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.25*cm, datetime.now().strftime("%d %B %Y"))
    # Footer
    canvas.line(MARGIN, 1.5*cm, PAGE_W - MARGIN, 1.5*cm)
    canvas.drawCentredString(PAGE_W / 2, 1.0*cm, f"Page {doc.page}")
    canvas.restoreState()


# ── Table styles ──────────────────────────────────────────────────────────────

def _tbl_style():
    return TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  ACCENT),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  9),
        ("TOPPADDING",    (0, 0), (-1, 0),  7),
        ("BOTTOMPADDING", (0, 0), (-1, 0),  7),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 9),
        ("TEXTCOLOR",     (0, 1), (-1, -1), INK),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, ROW_ALT]),
        ("TOPPADDING",    (0, 1), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 9),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 9),
        ("LINEBELOW",     (0, 0), (-1, -2), 0.3, RULE),
        ("BOX",           (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ])


def _kv_style():
    """Key-value table — grey label, white value, no header row."""
    return TableStyle([
        ("FONTNAME",      (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",      (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR",     (0, 0), (0, -1), INK_LIGHT),
        ("TEXTCOLOR",     (1, 0), (1, -1), INK),
        ("BACKGROUND",    (0, 0), (0, -1), ROW_ALT),
        ("BACKGROUND",    (1, 0), (1, -1), WHITE),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("LINEBELOW",     (0, 0), (-1, -2), 0.3, RULE),
        ("BOX",           (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ])


# ── Component builders ────────────────────────────────────────────────────────

def _rule():
    return HRFlowable(width="100%", thickness=0.4, color=RULE, spaceAfter=8, spaceBefore=2)


def _gap(h=8):
    return Spacer(1, h)


def _bullet(text, s):
    return Paragraph(f"·  {text}", s["bullet"])


def _conf_tag(level, s):
    style = {"High": s["conf_high"], "Medium": s["conf_med"], "Low": s["conf_low"]}.get(level, s["conf_low"])
    label = {"High": "● High confidence", "Medium": "● Medium confidence", "Low": "● Low confidence"}.get(level, level)
    return Paragraph(label, style)


def _insight_block(ins: InsightObject, s: dict) -> KeepTogether:
    items = [
        Paragraph(ins.title, s["h2"]),
        Paragraph(ins.claim, s["body"]),
        Paragraph(f"→  {ins.recommendation}", s["rec"]),
        _conf_tag(ins.confidence, s),
        _gap(4),
    ]
    # Evidence table
    for val in ins.evidence.values():
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
            try:
                headers = list(val[0].keys())
                rows = [[str(r.get(h, "")) for h in headers] for r in val[:8]]
                col_w = CONTENT_W / len(headers)
                tbl = Table([headers] + rows, colWidths=[col_w] * len(headers))
                tbl.setStyle(_tbl_style())
                items += [_gap(4), tbl, _gap(4)]
            except Exception:
                pass
    items.append(_rule())
    return KeepTogether(items)


# ── Main function ─────────────────────────────────────────────────────────────

def generate_pdf(
    quality_report: QualityReport,
    insights: list[InsightObject],
    forecast: ForecastResult | None,
    log_summary: str = "",
    account_name: str = "Your Account",
) -> bytes:

    buffer = io.BytesIO()
    s = _S()

    doc = BaseDocTemplate(
        buffer, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=2.2*cm, bottomMargin=2.2*cm,
        title="SD2SR+ Social Strategy Report",
    )

    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[
            Frame(MARGIN, 2*cm, CONTENT_W, PAGE_H - 4*cm, id="cover")
        ], onPage=_on_cover),
        PageTemplate(id="main", frames=[
            Frame(MARGIN, 2*cm, CONTENT_W, PAGE_H - 4.4*cm, id="main")
        ], onPage=_on_page),
    ])

    story = []

    # ── COVER ──────────────────────────────────────────────────────────────────
    story.append(_gap(72))
    story.append(Paragraph("SD2SR+", s["cover_sub"]))
    story.append(_gap(4))
    story.append(Paragraph("Social Data<br/>Strategy Report", s["cover_title"]))
    story.append(_gap(16))
    story.append(HRFlowable(width="25%", thickness=2.5, color=ACCENT, spaceAfter=20))

    cover_data = [
        ["Account",        account_name],
        ["Period",         f"{quality_report.date_start}  →  {quality_report.date_end}"],
        ["Posts analysed", str(quality_report.total_posts)],
        ["Generated",      datetime.now().strftime("%d %B %Y")],
        ["Data confidence",quality_report.confidence],
    ]
    cover_tbl = Table(cover_data, colWidths=[4.2*cm, CONTENT_W - 4.2*cm])
    cover_tbl.setStyle(_kv_style())
    story.append(cover_tbl)
    story.append(PageBreak())

    # ── 1. EXECUTIVE SUMMARY ───────────────────────────────────────────────────
    story.append(Paragraph("1.  Executive Summary", s["h1"]))
    story.append(_rule())
    story.append(Paragraph(
        f"This report analyses <b>{quality_report.total_posts} posts</b> over "
        f"<b>{quality_report.date_range_days} days</b> "
        f"({quality_report.date_start} to {quality_report.date_end}). "
        f"Data quality confidence: <b>{quality_report.confidence}</b> "
        f"(score {quality_report.confidence_score:.0f}/100).",
        s["body"],
    ))
    story.append(_gap(6))
    for ins in insights[:5]:
        story.append(_bullet(ins.claim, s))
    if forecast and forecast.confidence in ("High", "Medium"):
        story.append(_bullet(
            f"Predicted engagement for your next post: {forecast.next_post_prediction:.0f} "
            f"(range {forecast.prediction_interval_low:.0f}–{forecast.prediction_interval_high:.0f}).",
            s,
        ))
    story.append(_gap(14))

    # ── 2. DATA QUALITY ────────────────────────────────────────────────────────
    story.append(Paragraph("2.  Data Quality & Coverage", s["h1"]))
    story.append(_rule())
    qr_rows = [[k, v] for k, v in quality_report.to_dict().items()]
    qr_tbl = Table(qr_rows, colWidths=[6.5*cm, CONTENT_W - 6.5*cm])
    qr_tbl.setStyle(_kv_style())
    story.append(qr_tbl)
    story.append(_gap(8))
    if quality_report.confidence_reasons:
        story.append(Paragraph("Confidence factors:", s["h3"]))
        for r in quality_report.confidence_reasons:
            story.append(_bullet(r, s))
    if quality_report.timestamp_gaps:
        story.append(Paragraph(
            f"Note: {len(quality_report.timestamp_gaps)} posting gap(s) over 30 days detected — "
            "excluded from trend calculations.",
            s["small"],
        ))
    story.append(_gap(14))

    # ── 3. AUDIENCE & ENGAGEMENT ───────────────────────────────────────────────
    story.append(Paragraph("3.  Audience & Engagement Signals", s["h1"]))
    story.append(_rule())
    eng_insights = [i for i in insights if i.section == "Audience & Engagement"]
    if eng_insights:
        for ins in eng_insights:
            story.append(_insight_block(ins, s))
    else:
        story.append(Paragraph("Insufficient engagement data for this section.", s["body"]))
    story.append(_gap(14))

    # ── 4. CONTENT PERFORMANCE ─────────────────────────────────────────────────
    story.append(Paragraph("4.  Content Performance Drivers", s["h1"]))
    story.append(_rule())
    cont_insights = [i for i in insights if i.section == "Content Performance"]
    if cont_insights:
        for ins in cont_insights:
            story.append(_insight_block(ins, s))
    else:
        story.append(Paragraph("Not enough data to identify content drivers.", s["body"]))
    story.append(_gap(14))

    # ── 5. PREDICTIVE OUTLOOK ──────────────────────────────────────────────────
    story.append(Paragraph("5.  Predictive Outlook", s["h1"]))
    story.append(_rule())
    if forecast and forecast.confidence in ("High", "Medium"):
        story.append(Paragraph(
            f"Model: <b>{forecast.model_name}</b>  ·  Confidence: <b>{forecast.confidence}</b>",
            s["body"],
        ))
        story.append(_gap(6))
        fc_rows = [
            ["Metric", "Value"],
            ["Predicted engagement (next post)",  f"{forecast.next_post_prediction:.0f}"],
            ["Prediction range (90%)",            f"{forecast.prediction_interval_low:.0f} – {forecast.prediction_interval_high:.0f}"],
            ["Model MAE",                          f"{forecast.mae:.1f}"],
            ["Baseline MAE (rolling mean)",        f"{forecast.baseline_mae:.1f}"],
            ["Performance vs baseline",            forecast.mae_vs_baseline.upper()],
        ]
        fc_tbl = Table(fc_rows, colWidths=[9*cm, CONTENT_W - 9*cm])
        fc_tbl.setStyle(_tbl_style())
        story.append(fc_tbl)
        story.append(_gap(10))
        if forecast.feature_importances:
            story.append(Paragraph("Top engagement drivers:", s["h3"]))
            for feat, imp in list(forecast.feature_importances.items())[:5]:
                filled = int(imp * 20)
                bar = "█" * filled + "░" * (20 - filled)
                story.append(Paragraph(
                    f"{feat.replace('_', ' ').title():<30} {bar}  ({imp:.2f})",
                    ParagraphStyle("bar", fontName="Courier", fontSize=8.5, leading=13,
                                   textColor=INK_LIGHT, spaceAfter=3),
                ))
        story.append(_gap(6))
        story.append(Paragraph("See Appendix for model card and limitations.", s["small"]))
    elif forecast:
        story.append(Paragraph(
            f"Model trained ({forecast.model_name}) but confidence is too low to report. "
            f"MAE {forecast.mae:.1f} vs baseline {forecast.baseline_mae:.1f}. "
            "Collect more posts and re-run.",
            s["body"],
        ))
    else:
        story.append(Paragraph(
            "Minimum 20 posts required for predictive modelling.", s["body"],
        ))
    story.append(_gap(14))

    # ── 6. ACTION PLAN ─────────────────────────────────────────────────────────
    story.append(Paragraph("6.  14-Day Action Plan", s["h1"]))
    story.append(_rule())
    story.append(Paragraph(
        "Derived from the insights above. Test one variable at a time.", s["body"],
    ))
    story.append(_gap(6))
    for i, action in enumerate(_build_action_plan(insights, forecast), 1):
        story.append(Paragraph(f"<b>{i}.</b>  {action}", s["bullet"]))
    story.append(_gap(14))

    # ── 7. APPENDIX ────────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("7.  Appendix", s["h1"]))
    story.append(_rule())

    story.append(Paragraph("Metric Definitions", s["h2"]))
    defs = [
        ["Metric", "Definition"],
        ["Engagement Total",     "Likes + comments + saves + shares per post"],
        ["Rolling 7 Engagement", "7-post moving average of engagement total"],
        ["Cadence Gap (days)",    "Days since the previous post (clipped at 60)"],
        ["Caption Bucket",        "empty / short <50 / medium <150 / long <300 / very long"],
        ["Is Top 20%",            "Post in the top 20th percentile of engagement"],
        ["MAE",                   "Mean Absolute Error — average error in engagement units"],
        ["Data Confidence",       "Composite score from sample size, missingness, and duplicates"],
    ]
    defs_tbl = Table(defs, colWidths=[5.5*cm, CONTENT_W - 5.5*cm])
    defs_tbl.setStyle(_tbl_style())
    story.append(defs_tbl)
    story.append(_gap(14))

    if forecast:
        story.append(Paragraph("Model Card", s["h2"]))
        card = [
            ["Model",         forecast.model_name],
            ["Task",          "Engagement forecasting (regression)"],
            ["Validation",    "Rolling time-based train/test split — no data leakage"],
            ["Train posts",   str(forecast.n_train)],
            ["Test posts",    str(forecast.n_test)],
            ["MAE",           f"{forecast.mae:.2f}"],
            ["Baseline MAE",  f"{forecast.baseline_mae:.2f}"],
            ["vs Baseline",   forecast.mae_vs_baseline.upper()],
            ["Intended use",  "Near-term engagement guidance only"],
        ]
        card_tbl = Table(card, colWidths=[5.5*cm, CONTENT_W - 5.5*cm])
        card_tbl.setStyle(_kv_style())
        story.append(card_tbl)
        story.append(_gap(8))
        story.append(Paragraph("Limitations:", s["h3"]))
        for lim in forecast.limitations:
            story.append(_bullet(lim, s))
        story.append(_gap(14))

    story.append(Paragraph("Ingestion Log", s["h2"]))
    story.append(Paragraph(log_summary or "No log events recorded.", s["log"]))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()


def _build_action_plan(insights, forecast):
    actions = [i.recommendation for i in insights[:5] if i.recommendation]
    if forecast and forecast.confidence in ("High", "Medium") and forecast.feature_importances:
        top = list(forecast.feature_importances.keys())[0]
        actions.append(
            f"Optimise {top.replace('_', ' ')} — the strongest predictor in the forecast model."
        )
    if len(actions) < 3:
        actions += [
            "Post at least 4 times per week for 2 weeks to build a reliable data sample.",
            "Test one new content format and compare engagement after 10 posts.",
        ]
    return actions[:6]