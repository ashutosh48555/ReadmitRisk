"""One-page PDF discharge report."""

from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .features import LABELS
from .model import Prediction

TIER_COLORS = {"High": "#B42318", "Medium": "#B54708", "Low": "#3B7A57"}


def pdf_report(patient: dict, pred: Prediction, actions: list[str], note: str | None = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="ReadmitRisk discharge report")
    base = getSampleStyleSheet()
    ink = colors.HexColor("#1C2B36")
    h1 = ParagraphStyle("h1", parent=base["Title"], alignment=0, fontSize=18, textColor=ink, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontSize=12, textColor=ink, spaceBefore=10)
    body = ParagraphStyle("body", parent=base["BodyText"], fontSize=10, leading=14, textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#52606D"))
    tier_color = TIER_COLORS[pred.tier]

    story = [
        Paragraph("ReadmitRisk discharge report", h1),
        Paragraph(datetime.now().strftime("Generated %d %b %Y, %H:%M"), small),
        Spacer(1, 8),
        Paragraph(f'<font size="24" color="{tier_color}"><b>{pred.risk:.0%}</b></font>'
                  f'&nbsp;&nbsp;chance of readmission within 30 days', body),
        Spacer(1, 6),
        Paragraph(f'<font color="{tier_color}"><b>{pred.tier} risk tier.</b></font> '
                  f'About {pred.tier_readmit_rate:.0%} of past patients in this tier were readmitted.', body),
        Paragraph("What raised the score", h2),
    ]
    for r in pred.reasons_up or []:
        story.append(Paragraph(f"{r.label}: <b>{r.value}</b>", body))
    if not pred.reasons_up:
        story.append(Paragraph("No single factor stood out.", body))
    story.append(Paragraph("What lowered the score", h2))
    for r in pred.reasons_down or []:
        story.append(Paragraph(f"{r.label}: <b>{r.value}</b>", body))
    story.append(Paragraph("Suggested discharge steps", h2))
    for a in actions:
        story.append(Paragraph(f"• {a}", body))
    if note:
        story += [Paragraph("Care-team note (AI-generated, review before use)", h2),
                  Paragraph(note.replace("\n", "<br/>"), body)]

    story.append(Paragraph("Patient details entered", h2))
    rows = [[LABELS.get(k, k), str(v)] for k, v in patient.items()]
    table = Table(rows, colWidths=[70 * mm, 90 * mm])
    table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), ink),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E2EA")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story += [table, Spacer(1, 10), Paragraph(
        "Decision support only. This estimate comes from a model trained on 1999-2008 US hospital "
        "data and has not been clinically validated. It does not replace clinical judgement.", small)]
    doc.build(story)
    return buf.getvalue()
