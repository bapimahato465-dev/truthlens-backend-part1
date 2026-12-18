import io
import json
from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..db import get_analysis

router = APIRouter(prefix="/api", tags=["report"])


def _verdict_color(verdict: str):
    v = (verdict or "").lower()
    if "fake" in v:
        return colors.HexColor("#dc2626")
    if "suspicious" in v:
        return colors.HexColor("#d97706")
    return colors.HexColor("#16a34a")


def _build_pdf_report(record: dict) -> io.BytesIO:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TLTitle",
        parent=styles["Heading1"],
        fontSize=22,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "TLSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=16,
    )
    section_style = ParagraphStyle(
        "TLSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "TLBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )

    # Parse stored result payload safely
    raw_result = record.get("result") or record.get("data") or {}
    if isinstance(raw_result, str):
        try:
            raw_result = json.loads(raw_result)
        except Exception:
            raw_result = {}

    verdict = str(record.get("verdict") or raw_result.get("verdict") or "Unknown")
    confidence = float(record.get("confidence") or raw_result.get("confidence") or 0.0)
    combined_score = float(raw_result.get("combined_score", 1.0 - confidence))
    kind = str(record.get("kind") or record.get("type") or raw_result.get("kind") or "unknown").upper()
    filename = str(record.get("filename") or raw_result.get("filename") or "N/A")
    model_id = str(raw_result.get("model_id") or "n/a")
    scan_id = str(record.get("id") or "N/A")
    created_at = str(record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    reasons = raw_result.get("reasons") or ["No detailed reasons recorded."]

    story = []
    story.append(Paragraph("TruthLens Verification Report", title_style))
    story.append(
        Paragraph(
            f"Multimodal Deepfake &amp; Misinformation Analysis • Scan ID: #{scan_id}",
            subtitle_style,
        )
    )

    # Summary Table
    v_color = _verdict_color(verdict)
    summary_data = [
        ["Field", "Value"],
        ["Modality", kind],
        ["Target / Filename", filename[:80]],
        ["Verdict", verdict],
        ["Confidence", f"{confidence * 100:.1f}%"],
        ["Risk / Fake Score", f"{combined_score * 100:.1f}%"],
        ["Engine / Model", model_id],
        ["Timestamp", created_at],
    ]
    tbl = Table(summary_data, colWidths=[2.1 * inch, 4.6 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("TEXTCOLOR", (1, 3), (1, 3), v_color),
                ("FONTNAME", (1, 3), (1, 3), "Helvetica-Bold"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 14))

    # Analysis Reasons
    story.append(Paragraph("Key Findings &amp; Reasons", section_style))
    for r in reasons:
        safe_r = str(r).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(f"• {safe_r}", body_style))
        story.append(Spacer(1, 4))

    # Optional Provenance SHA-256
    if raw_result.get("sha256"):
        story.append(Spacer(1, 8))
        story.append(Paragraph("Digital Fingerprint (SHA-256)", section_style))
        story.append(Paragraph(str(raw_result["sha256"]), body_style))

    # Footer Note
    story.append(Spacer(1, 20))
    story.append(
        Paragraph(
            "Generated automatically by TruthLens. Automated verification results should be used "
            "as a decision-support indicator alongside manual fact-checking.",
            subtitle_style,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf


@router.get("/report/{scan_id}")
def download_pdf_report(scan_id: int):
    record = get_analysis(scan_id)
    if not record:
        raise HTTPException(404, f"Scan with id {scan_id} not found.")

    pdf_buf = _build_pdf_report(record)
    headers = {
        "Content-Disposition": f'attachment; filename="truthlens_report_{scan_id}.pdf"'
    }
    return StreamingResponse(pdf_buf, media_type="application/pdf", headers=headers)