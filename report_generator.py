"""Generate PDF reports for resume analysis."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

def _join_list(values: list[str] | tuple[str, ...] | None) -> str:
    if not values:
        return "None"
    return ", ".join(str(value) for value in values)


def _join_feedback(feedback: dict[str, dict[str, str]] | None) -> str:
    if not feedback:
        return "None"
    rows = []
    for section, details in feedback.items():
        rows.append(
            f"{section}: {details.get('status', '')} - {details.get('feedback', '')}"
        )
    return " | ".join(rows)


def _join_weaknesses(weaknesses: list[dict[str, str]] | None) -> str:
    if not weaknesses:
        return "None"
    return " | ".join(
        f"{item.get('weakness', '')}: {item.get('improvement', '')}"
        for item in weaknesses
    )


def create_report_row(
    category_prediction: dict[str, Any],
    analysis: dict[str, Any],
    filename: str = "Uploaded Resume",
) -> dict[str, Any]:
    return {
        "filename": filename,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_role": category_prediction.get("category", "Unknown"),
        "model_confidence": category_prediction.get("confidence", 0),
        "ats_score": analysis.get("ats_score", 0),
        "job_match_percentage": analysis.get("job_match_percentage", 0),
        "summary_quality_score": analysis.get("summary_quality_score", 0),
        "skills_relevance_score": analysis.get("skills_relevance_score", 0),
        "skill_match_percentage": analysis.get("skill_match_percentage", 0),
        "missing_keywords": _join_list(analysis.get("missing_keywords", [])),
        "matching_skills": _join_list(analysis.get("matching_skills", [])),
        "missing_skills": _join_list(analysis.get("missing_skills", [])),
        "ats_improvement_roadmap": " | ".join(analysis.get("ats_improvement_roadmap", [])),
        "seo_optimized_summary": analysis.get("seo_optimized_summary", ""),
        "section_feedback": _join_feedback(analysis.get("section_feedback", {})),
        "weaknesses_analysis": _join_weaknesses(analysis.get("weaknesses_analysis", [])),
        "suggestions": " | ".join(analysis.get("resume_improvement_suggestions", analysis.get("suggestions", []))),
    }


def generate_pdf_report(
    category_prediction: dict[str, Any],
    analysis: dict[str, Any],
    filename: str = "Uploaded Resume",
) -> bytes:
    """Generate a clean PDF analysis report."""

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#102033"),
        fontSize=20,
        spaceAfter=14,
    )
    small_style = ParagraphStyle(
        "Small",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
    )

    row = create_report_row(category_prediction, analysis, filename)
    story = [
        Paragraph("CareerFit AI Report", title_style),
        Paragraph(f"File: {row['filename']}", styles["BodyText"]),
        Paragraph(f"Created At: {row['created_at']}", styles["BodyText"]),
        Spacer(1, 12),
    ]

    summary_data = [
        ["Predicted Role", row["predicted_role"]],
        ["Model Confidence", f"{row['model_confidence']}%"],
        ["ATS Score", f"{row['ats_score']}%"],
        ["Job Match", f"{row['job_match_percentage']}%"],
        ["Summary Quality", f"{row['summary_quality_score']}%"],
        ["Skills Relevance", f"{row['skills_relevance_score']}%"],
        ["Skill Match", f"{row['skill_match_percentage']}%"],
    ]
    summary_table = Table(summary_data, colWidths=[2.1 * inch, 4.6 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF2F8")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#102033")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D3E0")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 14)])

    detail_data = [
        ["Matching Skills", Paragraph(row["matching_skills"], small_style)],
        ["Missing Keywords", Paragraph(row["missing_keywords"], small_style)],
        ["Missing Skills", Paragraph(row["missing_skills"], small_style)],
        ["Optimized Summary", Paragraph(row["seo_optimized_summary"], small_style)],
        ["ATS Roadmap", Paragraph(row["ats_improvement_roadmap"], small_style)],
        ["Section Feedback", Paragraph(row["section_feedback"], small_style)],
        ["Weaknesses", Paragraph(row["weaknesses_analysis"], small_style)],
        ["Suggestions", Paragraph(row["suggestions"], small_style)],
    ]
    detail_table = Table(detail_data, colWidths=[1.7 * inch, 5.0 * inch])
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F6F8FA")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8DEE6")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(detail_table)

    doc.build(story)
    return buffer.getvalue()
