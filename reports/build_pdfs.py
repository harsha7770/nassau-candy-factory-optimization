"""Build print-ready PDF deliverables from the Markdown Research Paper and
Executive Summary for Government Stakeholders using ReportLab.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPORTS_DIR = Path(__file__).resolve().parent


def _inline_md_to_html(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2" color="#4b2354"><u>\1</u></a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="9">\1</font>', text)
    return text


def render_markdown_to_pdf(md_path: Path, pdf_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "DocTitle", parent=styles["Title"], fontSize=18, leading=22, textColor=colors.HexColor("#2b193d"), spaceAfter=10
    )
    s_h2 = ParagraphStyle(
        "DocH2", parent=styles["Heading2"], fontSize=13, leading=16, textColor=colors.HexColor("#4b2354"), spaceBefore=12, spaceAfter=6
    )
    s_h3 = ParagraphStyle(
        "DocH3", parent=styles["Heading3"], fontSize=11, leading=14, textColor=colors.HexColor("#1b7f79"), spaceBefore=8, spaceAfter=4
    )
    s_body = ParagraphStyle(
        "DocBody", parent=styles["Normal"], fontSize=9.8, leading=14, textColor=colors.HexColor("#222222"), spaceAfter=6
    )
    s_bullet = ParagraphStyle(
        "DocBullet", parent=s_body, leftIndent=16, firstLineIndent=-10, spaceAfter=4
    )

    story = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Image embed
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_m:
            img_rel = img_m.group(2)
            img_file = (md_path.parent / img_rel).resolve()
            if img_file.exists():
                story.append(Spacer(1, 4))
                img = Image(str(img_file), width=6.9 * inch, height=2.75 * inch, kind="proportional")
                story.append(img)
                story.append(Spacer(1, 6))
            i += 1
            continue

        # Markdown Table
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for idx, tl in enumerate(tbl_lines):
                if idx == 1 and set(tl.replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    continue
                cells = [Paragraph(_inline_md_to_html(c.strip()), ParagraphStyle("TC", parent=s_body, fontSize=8.2, leading=10.5, spaceAfter=0)) for c in tl.strip("|").split("|")]
                rows.append(cells)
            if rows:
                n_cols = len(rows[0])
                col_w = (7.0 * inch) / n_cols
                t = Table(rows, colWidths=[col_w] * n_cols, repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4b2354")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f4f9")]),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 8))
            continue

        if line.startswith("# "):
            story.append(Paragraph(_inline_md_to_html(line[2:].strip()), s_title))
        elif line.startswith("## "):
            story.append(Paragraph(_inline_md_to_html(line[3:].strip()), s_h2))
        elif line.startswith("### "):
            story.append(Paragraph(_inline_md_to_html(line[4:].strip()), s_h3))
        elif line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            bullet_txt = re.sub(r"^(-\s+|\d+\.\s+)", "", line)
            prefix = "• " if line.startswith("- ") else re.match(r"^\d+\.", line).group(0) + " "
            story.append(Paragraph(prefix + _inline_md_to_html(bullet_txt), s_bullet))
        else:
            story.append(Paragraph(_inline_md_to_html(line), s_body))
        i += 1

    doc.build(story)


if __name__ == "__main__":
    render_markdown_to_pdf(
        REPORTS_DIR / "Research_Paper.md",
        REPORTS_DIR / "Nassau_Candy_Research_Paper.pdf",
    )
    render_markdown_to_pdf(
        REPORTS_DIR / "Executive_Summary_Government_Stakeholders.md",
        REPORTS_DIR / "Executive_Summary_Government_Stakeholders.pdf",
    )
    print("Generated both PDF reports successfully.")
