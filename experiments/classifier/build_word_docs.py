"""Build strict formal publication Word (.docx) files (EN & CN) with all 7 tables and 7 300-DPI figures."""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT_DIR = REPORTS / "word"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "bottom", "left", "right"):
        el = OxmlElement(f"w:{side}")
        if side == "top" and top:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(top))
            el.set(qn("w:color"), "222222")
        elif side == "bottom" and bottom:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(bottom))
            el.set(qn("w:color"), "222222")
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_run_font(run, font_name, size_pt=None, bold=None, italic=None, color_rgb=None):
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def add_rich_text(paragraph, text, font_name, size_pt=10.5, force_bold=False):
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    cleaned = cleaned.replace("\\*", "*")
    # Parse bold (**...**) first, then italic (*...*) and inline code (`...`) inside each segment
    bold_parts = re.split(r"(\*\*.*?\*\*)", cleaned)
    for bpart in bold_parts:
        if not bpart:
            continue
        is_bold = force_bold
        inner = bpart
        if bpart.startswith("**") and bpart.endswith("**") and len(bpart) > 4:
            is_bold = True
            inner = bpart[2:-2]
        sub_parts = re.split(r"(`[^`]+`|\*[^*]+\*)", inner)
        for sp in sub_parts:
            if not sp:
                continue
            if sp.startswith("`") and sp.endswith("`") and len(sp) > 2:
                r = paragraph.add_run(sp[1:-1])
                set_run_font(r, font_name, size_pt=size_pt, bold=is_bold)
            elif sp.startswith("*") and sp.endswith("*") and len(sp) > 2:
                r = paragraph.add_run(sp[1:-1])
                set_run_font(r, font_name, size_pt=size_pt, bold=is_bold, italic=True)
            else:
                # Strip any stray unmatched markdown markers
                clean_txt = sp.replace("**", "").replace("`", "")
                if clean_txt:
                    r = paragraph.add_run(clean_txt)
                    set_run_font(r, font_name, size_pt=size_pt, bold=is_bold)


def add_md_table(doc, table_lines, font_name, font_size=7.5):
    rows = []
    for ln in table_lines:
        s = ln.strip().strip("|")
        cells = [c.strip() for c in s.split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return
    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for r_idx, row_vals in enumerate(rows):
        # Keep header & rows from splitting awkwardly across pages
        trPr = table.rows[r_idx]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            if r_idx == 0:
                set_cell_shading(cell, "EAF0F6")
                set_cell_borders(cell, top=12, bottom=8)
                add_rich_text(p, val, font_name, size_pt=font_size, force_bold=True)
            elif r_idx == len(rows) - 1:
                set_cell_borders(cell, bottom=12)
                add_rich_text(p, val, font_name, size_pt=font_size)
            else:
                set_cell_borders(cell)
                add_rich_text(p, val, font_name, size_pt=font_size)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc, img_path: Path, caption: str, font_name: str, width_in=6.2):
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    add_rich_text(p_cap, caption, font_name, size_pt=9.0)


def render_markdown_to_doc(doc, md_text, font_name, body_size=10.5, table_size=7.3):
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()
        if not stripped or stripped == "---":
            i += 1
            continue
        if stripped.startswith("![") and "](" in stripped and stripped.endswith(")"):
            m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
            if m:
                cap_text, rel_path = m.group(1), m.group(2)
                img_path = REPORTS / rel_path
                add_figure(doc, img_path, cap_text, font_name=font_name, width_in=6.3)
                i += 1
                continue
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            add_md_table(doc, tbl, font_name, font_size=table_size)
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(stripped[2:].strip())
            set_run_font(r, font_name, size_pt=15.0, bold=True, color_rgb=(20, 45, 75))
        elif stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(stripped[3:].strip())
            set_run_font(r, font_name, size_pt=12.5, bold=True, color_rgb=(25, 65, 95))
        elif stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            add_rich_text(p, stripped[4:].strip(), font_name, size_pt=10.8, force_bold=True)
            for run in p.runs:
                run.font.color.rgb = RGBColor(40, 80, 110)
        elif stripped.startswith("- ") or re.match(r"^\d+\.\s", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.25
            line_body = "• " + stripped[2:] if stripped.startswith("- ") else stripped
            add_rich_text(p, line_body, font_name, size_pt=body_size)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.3
            add_rich_text(p, stripped, font_name, size_pt=body_size)
        i += 1


def setup_document(margins_in=0.8):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(margins_in)
        sec.bottom_margin = Inches(margins_in)
        sec.left_margin = Inches(margins_in)
        sec.right_margin = Inches(margins_in)
    return doc


def build_en():
    md = (REPORTS / "MANUSCRIPT_FINAL_EN.md").read_text(encoding="utf-8")
    supp_path = REPORTS / "SUPPLEMENTARY_MATERIAL_EN.md"
    if supp_path.exists():
        supp_md = supp_path.read_text(encoding="utf-8")
        # Strip duplicate title line in supplementary
        supp_body = "\n".join(ln for ln in supp_md.splitlines() if not ln.startswith("**Beyond Accuracy"))
        md = md.strip() + "\n\n---\n\n" + supp_body.replace("# Supplementary Material", "## Supplementary Material", 1)
    doc = setup_document(0.8)
    render_markdown_to_doc(doc, md, font_name="Times New Roman", body_size=10.5, table_size=7.2)

    out = OUT_DIR / "Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation - Probability Calibration, Adaptive Conformal Prediction, and Model Scaling.docx"
    doc.save(str(out))
    print("SAVED:", out)


def build_cn():
    md = (REPORTS / "MANUSCRIPT_FINAL_CN.md").read_text(encoding="utf-8")
    doc = setup_document(0.8)
    render_markdown_to_doc(doc, md, font_name="Microsoft YaHei", body_size=10.5, table_size=7.2)

    out = OUT_DIR / "超越准确率的中医证候辨识研究——概率校准、自适应共形预测与模型规模效应.docx"
    doc.save(str(out))
    print("SAVED:", out)


if __name__ == "__main__":
    build_en()
    build_cn()
