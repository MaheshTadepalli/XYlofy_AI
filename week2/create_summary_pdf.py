"""Create the one-page non-technical HR summary PDF."""

from __future__ import annotations

import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "EmployeeAttrition_Mahesh"
SUMMARY_SOURCE = OUT / "summary_source.txt"
SUMMARY_PDF = OUT / "summary.pdf"
SUBMISSION_ZIP = ROOT / "EmployeeAttrition_Mahesh.zip"


def read_sections() -> tuple[str, list[str]]:
    text = SUMMARY_SOURCE.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = lines[0]
    body = lines[1:]
    return title, body


def build_pdf() -> None:
    title, body = read_sections()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1d2528"),
        spaceAfter=14,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.7,
        leading=13,
        textColor=colors.HexColor("#222222"),
        spaceAfter=8,
    )
    recommendation_style = ParagraphStyle(
        "Recommendation",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-12,
    )

    doc = SimpleDocTemplate(
        str(SUMMARY_PDF),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.55 * inch,
        title=title,
        author="Mahesh",
    )

    story = [Paragraph(title, title_style), Spacer(1, 3)]
    for line in body:
        style = recommendation_style if line.startswith(("1.", "2.")) else body_style
        story.append(Paragraph(line, style))

    doc.build(story)


def refresh_zip() -> None:
    required_files = [
        OUT / "analysis.ipynb",
        OUT / "HR_Attrition.csv",
        OUT / "summary.pdf",
    ]
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in required_files:
            zf.write(path, path.relative_to(ROOT))
        for path in sorted((OUT / "charts").glob("*.png")):
            zf.write(path, path.relative_to(ROOT))


def main() -> None:
    if not SUMMARY_SOURCE.exists():
        raise FileNotFoundError(f"Missing summary source: {SUMMARY_SOURCE}")
    build_pdf()
    refresh_zip()
    print(f"Created {SUMMARY_PDF}")
    print(f"Updated {SUBMISSION_ZIP}")


if __name__ == "__main__":
    main()
