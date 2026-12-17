"""
Builds a downloadable PDF report from one structured assessment turn
(see MedicalRAGChatbot.answer()'s return shape in src/rag_chain.py),
so the user can save or hand the assessment to a doctor.

All model- and user-supplied text is XML-escaped before being placed
in a ReportLab Paragraph, since Paragraph markup is a small HTML-like
dialect -- an unescaped "<" or "&" in a symptom description or an LLM
response would otherwise raise a parse error and break the download.

RISK_LEGEND, RISK_VS_LIKELIHOOD, and CONFIDENCE_NOTE are also imported
directly by app.py, so the risk-level legend and the "AI confidence"
tooltip shown in the dashboard use the exact same wording as the PDF.
"""
import io
from datetime import datetime
from xml.sax.saxutils import escape as _xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    ListFlowable, ListItem, HRFlowable,
)

RISK_COLORS = {
    "high": colors.HexColor("#D64545"),
    "moderate": colors.HexColor("#E08E0B"),
    "low": colors.HexColor("#2E9E5B"),
}

RISK_LEGEND = [
    ("Low", "Usually mild or self-limiting -- routine care is typically enough."),
    ("Moderate", "Worth seeing a doctor soon; not usually an emergency."),
    ("High", "Potentially serious -- seek medical care promptly."),
]

RISK_VS_LIKELIHOOD = (
    "Risk level and % likelihood are independent: a condition can be "
    "unlikely but still high-risk if it turns out to be correct, or "
    "likely but low-risk."
)

CONFIDENCE_NOTE = (
    "Reflects how confident the AI is in this overall assessment given "
    "the information provided -- not a measure of diagnostic accuracy, "
    "and not a substitute for a doctor's evaluation."
)


def _esc(text) -> str:
    return _xml_escape(str(text or ""))


def _risk_color(risk_level: str):
    return RISK_COLORS.get((risk_level or "").strip().lower(), colors.grey)


def _bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(_esc(item), style), leftIndent=10) for item in items],
        bulletType="bullet", start="circle",
    )


def _numbered(items, style):
    return ListFlowable(
        [ListItem(Paragraph(_esc(item), style), leftIndent=10) for item in items],
        bulletType="1",
    )


def build_pdf_report(question: str, structured: dict, sources: list,
                      hospitals: list = None) -> bytes:
    """Returns PDF file bytes for one assessment turn."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallGrey", fontSize=8.5, leading=11,
                               textColor=colors.grey))
    styles.add(ParagraphStyle(name="ConditionName", fontSize=13, leading=16,
                               spaceBefore=12, spaceAfter=1, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="ConditionCategory", fontSize=9, leading=12,
                               spaceAfter=4, textColor=colors.HexColor("#6b7590")))
    styles.add(ParagraphStyle(name="RiskBadge", fontSize=9, leading=12,
                               textColor=colors.white, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="SectionHead", fontSize=12, leading=15,
                               spaceBefore=16, spaceAfter=6, fontName="Helvetica-Bold",
                               textColor=colors.HexColor("#1a3a5c")))
    styles.add(ParagraphStyle(name="BodyLabel", fontSize=10, leading=13,
                               spaceBefore=4, fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="FactorFor", fontSize=9.5, leading=13,
                               textColor=colors.HexColor("#2E9E5B")))
    styles.add(ParagraphStyle(name="FactorAgainst", fontSize=9.5, leading=13,
                               textColor=colors.HexColor("#D64545")))

    story = []

    story.append(Paragraph("Preliminary Health Assessment Report", styles["Title"]))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%d %b %Y, %H:%M')} — "
        "AI-generated, not a medical diagnosis. Always consult a qualified doctor.",
        styles["SmallGrey"],
    ))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#dddddd")))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Reported symptoms / question", styles["SectionHead"]))
    story.append(Paragraph(_esc(question) or "(not provided)", styles["Normal"]))

    conf = structured.get("overall_confidence")
    if conf and str(conf).strip().lower() != "unknown":
        story.append(Paragraph(f"AI confidence in this assessment: {_esc(conf)}",
                                styles["BodyLabel"]))
        if structured.get("confidence_reason"):
            story.append(Paragraph(_esc(structured["confidence_reason"]), styles["SmallGrey"]))

    conditions = structured.get("conditions") or []
    story.append(Paragraph("Possible conditions", styles["SectionHead"]))
    story.append(Paragraph(
        "These are possibilities to discuss with a doctor, not a diagnosis. " +
        RISK_VS_LIKELIHOOD, styles["SmallGrey"],
    ))
    story.append(Spacer(1, 4))
    if not conditions:
        story.append(Paragraph("No specific conditions were identified from the "
                                "information provided.", styles["Normal"]))
    for c in conditions:
        name = c.get("name", "Unknown")
        category = c.get("category")
        risk = (c.get("risk_level") or "Unknown").strip()
        pct = c.get("likelihood_percent")

        story.append(Paragraph(_esc(name), styles["ConditionName"]))
        if category:
            story.append(Paragraph(_esc(category), styles["ConditionCategory"]))

        badge_label = _esc(risk.upper()) + " RISK"
        if isinstance(pct, (int, float)):
            badge_label += f"  ·  ~{int(pct)}% likelihood"
        badge = Table([[Paragraph(badge_label, styles["RiskBadge"])]],
                       colWidths=[6.5 * cm])
        badge.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), _risk_color(risk)),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(badge)
        story.append(Spacer(1, 5))

        if c.get("why"):
            story.append(Paragraph("Why this condition:", styles["BodyLabel"]))
            story.append(Paragraph(_esc(c["why"]), styles["Normal"]))

        if c.get("supporting_evidence"):
            story.append(Paragraph("Supporting evidence:", styles["BodyLabel"]))
            story.append(_bullets(c["supporting_evidence"], styles["Normal"]))

        key_factors = c.get("key_factors") or []
        if key_factors:
            story.append(Paragraph("Explainable AI — factors weighed:", styles["BodyLabel"]))
            for f in key_factors:
                effect = str(f.get("effect", "")).strip().lower()
                supports = effect.startswith("support")
                weight = f.get("weight", "Medium")
                mark = "✓ Supports" if supports else "✗ Against"
                style = styles["FactorFor"] if supports else styles["FactorAgainst"]
                story.append(Paragraph(
                    f"{mark} ({_esc(weight)} weight) — {_esc(f.get('factor', ''))}", style,
                ))

        story.append(Spacer(1, 4))

    if structured.get("image_findings"):
        story.append(Paragraph("Key visual features detected", styles["SectionHead"]))
        story.append(_bullets(structured["image_findings"], styles["Normal"]))

    if structured.get("doctor_summary"):
        story.append(Paragraph("Doctor summary", styles["SectionHead"]))
        story.append(Paragraph(_esc(structured["doctor_summary"]), styles["Normal"]))

    if structured.get("recommended_specialist"):
        story.append(Paragraph("Recommended specialist", styles["SectionHead"]))
        story.append(Paragraph(_esc(structured["recommended_specialist"]), styles["Normal"]))

    if structured.get("next_steps"):
        story.append(Paragraph("Recommended next steps", styles["SectionHead"]))
        story.append(_numbered(structured["next_steps"], styles["Normal"]))

    if structured.get("home_remedies"):
        story.append(Paragraph("Home care / self-care", styles["SectionHead"]))
        story.append(_bullets(structured["home_remedies"], styles["Normal"]))
        story.append(Paragraph("Home care does not replace medical advice.",
                                styles["SmallGrey"]))

    if structured.get("limitations"):
        story.append(Paragraph("Limitations of this assessment", styles["SectionHead"]))
        story.append(Paragraph(_esc(structured["limitations"]), styles["Normal"]))

    if structured.get("clarifying_questions"):
        story.append(Paragraph("Follow-up questions worth answering", styles["SectionHead"]))
        story.append(_bullets(structured["clarifying_questions"], styles["Normal"]))

    if sources:
        story.append(Paragraph("Medical sources referenced", styles["SectionHead"]))
        story.append(_bullets(
            [f"{s.get('title', 'Source')} — {s.get('source', '')}" for s in sources],
            styles["SmallGrey"],
        ))

    if hospitals:
        story.append(Paragraph("Nearby hospitals", styles["SectionHead"]))
        story.append(_bullets(
            [f"{h.get('name', 'Hospital')} — {h.get('distance_km', '?')} km — {h.get('address', '')}"
             for h in hospitals],
            styles["Normal"],
        ))

    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#dddddd")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        _esc(structured.get("closing_note")) or
        "This information is not a substitute for professional medical advice. "
        "If symptoms are severe, worsening, or you are concerned, please see a "
        "doctor or seek emergency care.",
        styles["SmallGrey"],
    ))

    doc.build(story)
    return buf.getvalue()