"""Build final synthesized IJMI double-anonymized submission package in reports/ijmi_submission_final/."""
import re
import shutil
import sys
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_word_docs as bwd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PKG = REPORTS / "ijmi_submission_final"
FIG_OUT = PKG / "figures_300dpi"
PKG.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)


def set_font(run, name="Times New Roman", size=11, bold=False, italic=False, color=None):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def new_doc():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
    return doc


def build_highlights():
    bullets = [
        "Grouping patient and history keys identified 2,509 test-linked TCM-SD records.",
        "Linear models led on accuracy; Qwen3.5-4B achieved the highest Macro-F1 (57.09%).",
        "Independent temperature scaling cut neural validation ECE from ~10% to 1.2%-2.2%.",
        "Randomized RAPS covered 90.8% overall (1.79 labels) but 56.6% of rare syndromes.",
        "Frozen conformal thresholds covered 16.1%-38.1% of labels on acupuncture notes.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"

    doc = new_doc()
    p = doc.add_paragraph()
    r = p.add_run("Highlights")
    set_font(r, size=14, bold=True, color=(20, 45, 75))
    p.paragraph_format.space_after = Pt(10)

    for b in bullets:
        bp = doc.add_paragraph()
        bp.paragraph_format.left_indent = Inches(0.25)
        bp.paragraph_format.space_after = Pt(6)
        bp.paragraph_format.line_spacing = 1.3
        r = bp.add_run(f"• {b}")
        set_font(r, size=11)

    out = PKG / "Highlights_IJMI.docx"
    doc.save(str(out))
    print("SAVED:", out, "| max_chars:", max(len(b) for b in bullets))


def build_title_page():
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Adaptive Conformal Prediction, and Model Scaling")
    set_font(r, size=14.5, bold=True, color=(20, 45, 75))

    lines = [
        ("Authors:", "Xilai Li¹ (ORCID: 0009-0003-9781-6507), Yue Wang¹*"),
        ("Affiliation:", "¹ School of Nursing, Anhui University of Chinese Medicine, Hefei 230012, China"),
        ("Corresponding Author:", "Yue Wang, School of Nursing, Anhui University of Chinese Medicine, No. 350 Longzihu Road, Hefei 230012, Anhui Province, China. E-mail: wy588@ahtcm.edu.cn"),
        ("First Author E-mail:", "yuzakikokuban@stu.ahtcm.edu.cn"),
        ("Running Title:", "Calibrated Conformal Prediction for TCM Syndrome Differentiation"),
        ("Word Count:", "Abstract: 283 words (including headings); Main text (Introduction to Conclusions): 3,361 words; 4 Main Tables; 6 Main Figures; 3 Supplementary Tables (S1–S3); 2 Supplementary Figures (S1–S2); 34 References."),
        ("CRediT Authorship Contribution Statement:", "Xilai Li: Conceptualization, Methodology, Software, Data curation, Formal analysis, Validation, Visualization, Writing – original draft. Yue Wang: Supervision, Clinical validation, Project administration, Writing – review & editing."),
        ("Funding:", "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."),
        ("Declaration of Competing Interest:", "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."),
        ("Ethics and Consent:", "This retrospective secondary analysis used exclusively publicly available, de-identified TCM-SD (CC BY-NC-SA 4.0) and TriCM-DF records. The study team did not recruit human participants or access identifiable personal health information; institutional ethics review and informed consent were not required."),
        ("Data and Code Availability:", "Analysis scripts, SHA-256 model-lock manifests, and aggregate evaluation outputs are publicly available at https://github.com/YuzakiKokuban/tcm-sd-calibration-conformal. Source clinical records are obtained separately from the original TCM-SD and TriCM-DF repositories."),
    ]
    for label, val in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.25
        r1 = p.add_run(label + " ")
        set_font(r1, size=10.5, bold=True)
        r2 = p.add_run(val)
        set_font(r2, size=10.5)

    out = PKG / "Title_Page_IJMI.docx"
    doc.save(str(out))
    print("SAVED:", out)


def build_cover_letter():
    doc = new_doc()
    p = doc.add_paragraph()
    r = p.add_run("December 10, 2026")
    set_font(r, size=11)
    p.paragraph_format.space_after = Pt(12)

    p = doc.add_paragraph()
    r = p.add_run("Dear Editors-in-Chief,\nInternational Journal of Medical Informatics")
    set_font(r, size=11, bold=True)
    p.paragraph_format.space_after = Pt(12)

    paras = [
        "We are pleased to submit our original research manuscript entitled \"Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Adaptive Conformal Prediction, and Model Scaling\" for consideration for publication in the International Journal of Medical Informatics.",
        "We evaluated how well clinical natural language classifiers recover the recorded syndrome in Traditional Chinese Medicine (TCM) notes across 148 overlapping categories, with particular attention to probability calibration, rare-syndrome uncertainty coverage, and local single-GPU deployment. Using connected-component deduplication over normalized patient and clinical-history keys, we excluded 2,509 development records linked to the official TCM-SD test set and locked ten model bundles via SHA-256 checksums before accessing test labels—comparing sparse character n-gram linear models, a zero-truncation sliding-window Chinese encoder, and four homologous sizes of quantized language model (Qwen3.5-0.8B to 9B) on one 16 GB GPU.",
        "Our evaluation highlights three findings directly relevant to clinical decision support and IJMI readers. First, model ranking depended on the evaluation dimension: sparse linear classifiers achieved the highest top-1 accuracy (84.41%), whereas Qwen3.5-4B achieved the highest 148-class Macro-F1 (57.09%), significantly outperforming LinearSVC (+3.02 percentage points, Holm-adjusted p = 0.028) and zero-truncation RoBERTa (+7.90 points, adjusted p = 0.003) while plateauing at 9B. Second, independent temperature scaling corrected marked post-training neural overconfidence (reducing validation ECE from 6.59%–10.06% to 1.23%–2.15%), and regularized adaptive prediction sets (RAPS) avoided the severe set inflation of deterministic APS (40.9–108.8 syndromes), averaging 1.794 syndromes on Qwen3.5-4B. Third, near-nominal marginal conformal coverage (90.78%) concealed substantial undercoverage in the rarest syndrome stratum (56.6%–59.8% for syndromes with 1–20 training cases), and frozen thresholds dropped to 16.1%–38.1% coverage under cross-specialty transfer to 3,482 acupuncture records before local recalibration.",
        "In accordance with IJMI's double-anonymized peer-review policy, the uploaded main manuscript and supplementary material have been fully anonymized, with all author details and the public code repository link provided on the separate Title Page. This retrospective secondary analysis used exclusively publicly available, de-identified TCM-SD and TriCM-DF records without human participant recruitment or access to identifiable health data. A completed TRIPOD+AI checklist is included. This manuscript is original, is not under consideration elsewhere, and both authors declare no competing interests.",
        "Thank you for your time and consideration. We look forward to hearing from you.",
    ]
    for text in paras:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        set_font(r, size=10.5)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run(
        "Sincerely,\n\n"
        "Yue Wang (Corresponding Author)\n"
        "School of Nursing, Anhui University of Chinese Medicine\n"
        "Hefei 230012, China\n"
        "E-mail: wy588@ahtcm.edu.cn\n\n"
        "On behalf of Xilai Li (ORCID: 0009-0003-9781-6507) and Yue Wang"
    )
    set_font(r, size=10.5)

    out = PKG / "Cover_Letter_IJMI.docx"
    doc.save(str(out))
    print("SAVED:", out)


def build_blinded_manuscript_and_supplementary():
    md = (REPORTS / "MANUSCRIPT_FINAL_EN.md").read_text(encoding="utf-8")
    # Remove author, affiliation, and corresponding author lines from top
    lines = md.splitlines()
    blinded_lines = []
    for ln in lines:
        if any(tok in ln for tok in ["Xilai Li", "Yue Wang", "Anhui University of Chinese Medicine", "wy588@ahtcm.edu.cn", "0009-0003-9781-6507"]):
            if ln.startswith("- **CRediT"):
                blinded_lines.append("- **CRediT Authorship Contribution Statement:** Omitted from the blinded manuscript for double-anonymized peer review and provided in full on the separate Title Page.")
            continue
        if "YuzakiKokuban/tcm-sd-calibration-conformal" in ln:
            ln = ln.replace(
                "https://github.com/YuzakiKokuban/tcm-sd-calibration-conformal",
                "[anonymized public repository URL provided on the Title Page for double-blind peer review]"
            )
        blinded_lines.append(ln)

    blinded_md = "\n".join(blinded_lines)
    for forbidden in ["Xilai", "Yue Wang", "Anhui", "wy588", "YuzakiKokuban", "0009-0003"]:
        assert forbidden not in blinded_md, f"Leak in blinded manuscript: {forbidden}"

    doc = bwd.setup_document(0.8)
    bwd.render_markdown_to_doc(doc, blinded_md, font_name="Times New Roman", body_size=10.5, table_size=7.2)
    out_ms = PKG / "Manuscript_IJMI_Blinded.docx"
    doc.save(str(out_ms))
    print("SAVED BLINDED MANUSCRIPT:", out_ms, "| tables:", len(doc.tables), "| inline_shapes:", len(doc.inline_shapes))

    supp_md = (REPORTS / "SUPPLEMENTARY_MATERIAL_EN.md").read_text(encoding="utf-8")
    doc_supp = bwd.setup_document(0.8)
    bwd.render_markdown_to_doc(doc_supp, supp_md, font_name="Times New Roman", body_size=10.5, table_size=7.2)
    out_supp = PKG / "Supplementary_Material_IJMI.docx"
    doc_supp.save(str(out_supp))
    print("SAVED SUPPLEMENTARY:", out_supp, "| tables:", len(doc_supp.tables), "| inline_shapes:", len(doc_supp.inline_shapes))


def export_standalone_figures():
    mapping = [
        ("fig0_study_design_flowchart.png", "Figure_1.png"),
        ("fig1_paradigm_and_calibration.png", "Figure_2.png"),
        ("fig2_homologous_scaling_and_input_ablation.png", "Figure_3.png"),
        ("fig6_preregistered_bootstrap_forest.png", "Figure_4.png"),
        ("fig3_conformal_pareto_and_explosion.png", "Figure_5.png"),
        ("fig4_stratum_coverage_heatmap.png", "Figure_6.png"),
        ("fig7_training_dynamics_and_calibration_before_after.png", "Figure_S1.png"),
        ("fig5_tricm_cross_specialty_shift.png", "Figure_S2.png"),
    ]
    for src_name, dst_name in mapping:
        src = REPORTS / "figures" / src_name
        assert src.exists(), f"Missing {src}"
        shutil.copy2(src, FIG_OUT / dst_name)
    print("EXPORTED 8 STANDALONE 300-DPI FIGURES (6 Main + 2 Supp) TO:", FIG_OUT)


if __name__ == "__main__":
    build_highlights()
    build_title_page()
    build_cover_letter()
    build_blinded_manuscript_and_supplementary()
    export_standalone_figures()
