"""Build complete IJMI (Elsevier) submission package: Highlights, Cover Letter, Title Page, TRIPOD+AI, & standalone Figures 1-8."""
import shutil
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PKG = REPORTS / "ijmi_submission"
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
        "Transitive graph deduplication quarantined 2,509 test-linked TCM-SD records.",
        "Qwen3.5-4B led Macro-F1 (57.09%) and calibrated NLL (0.6597) on one 16 GB GPU.",
        "Independent temperature scaling cut raw neural calibration error by 3.1x-8.2x.",
        "Regularized RAPS eliminated APS set explosion, reaching 1.79-syndrome sets.",
        "Retaining detection findings boosted every model; Qwen3.5-4B led domain shift.",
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
        ("Word Count:", "Abstract: 292 words; Main text (Introduction to Conclusions): ~3,985 words; 7 Tables; 8 Figures; 34 References."),
        ("CRediT Authorship Contribution Statement:", "Xilai Li: Conceptualization, Methodology, Software, Data curation, Formal analysis, Validation, Visualization, Writing – original draft. Yue Wang: Supervision, Clinical validation, Project administration, Writing – review & editing."),
        ("Funding:", "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."),
        ("Declaration of Competing Interest:", "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."),
        ("Ethics Approval:", "Ethical approval and informed consent were waived because this study performed secondary analysis exclusively on publicly available, de-identified datasets (TCM-SD, CC BY-NC-SA 4.0; TriCM-DF), with no recruitment of human participants and no access to identifiable personal health information."),
        ("Data and Code Availability:", "All analysis scripts, SHA-256 pre-registration lock manifests, and aggregate evaluation outputs are available at https://github.com/YuzakiKokuban/tcm-sd-calibration-conformal. Raw clinical records are not redistributed and must be obtained directly from the original dataset repositories."),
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
        "Automated Traditional Chinese Medicine (TCM) syndrome differentiation involves high-cardinality multi-class classification across more than one hundred clinically overlapping, severely long-tail syndromes that guide both medical prescriptions and syndrome-differentiation-based TCM nursing. While prior clinical NLP evaluations have focused primarily on top-1 accuracy under standard random splits, safe clinical deployment demands rigorous leakage control, trustworthy probability calibration, and distribution-free uncertainty sets that prevent automation bias on rare or ambiguous cases.",
        "In this pre-registered, single-GPU study on the 148-class TCM-SD benchmark (n = 54,152), we make four distinct contributions aligned with IJMI's mission in clinical decision support and patient safety: (1) we construct an undirected connected-component graph over normalized patient identifiers and medical histories to quarantine 2,509 test-connected records, sealing all 10 candidate model bundles with SHA-256 checksums prior to a single blind test pass; (2) we show that while tuned character n-gram linear baselines match 4B–9B LLMs in top-1 accuracy (~84.4% vs. ~84.1%), Qwen3.5-4B delivers statistically significant gains in 148-class Macro-F1, calibrated negative log-likelihood, and cross-specialty robustness on a single 16 GB local GPU; (3) we diagnose severe raw post-training neural overconfidence (ECE up to 10.06%) and catastrophic deterministic Adaptive Prediction Sets (APS) explosion (40.9–108.8 syndromes), demonstrating that independent temperature scaling plus Regularized APS (RAPS) restores compact ~1.79-syndrome sets while raising rare-syndrome coverage to 59.8% in a practical three-tier clinical triage protocol; and (4) we prove across all model families that preserving complete clinical examination findings (detection with zero truncation) outperforms mild class weighting, cross-specialty mixed training, and scaling from 4B to 9B.",
        "We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All analyses used exclusively publicly available, de-identified datasets (ethics approval waived), and all code, SHA-256 pre-registration manifests, and aggregate outputs are openly available to support full reproducibility. Both authors have read and approved the final manuscript and declare no competing interests.",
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


def export_standalone_figures():
    mapping = [
        ("fig0_study_design_flowchart.png", "Figure_1.png"),
        ("fig7_training_dynamics_and_calibration_before_after.png", "Figure_2.png"),
        ("fig1_paradigm_and_calibration.png", "Figure_3.png"),
        ("fig2_homologous_scaling_and_input_ablation.png", "Figure_4.png"),
        ("fig6_preregistered_bootstrap_forest.png", "Figure_5.png"),
        ("fig3_conformal_pareto_and_explosion.png", "Figure_6.png"),
        ("fig4_stratum_coverage_heatmap.png", "Figure_7.png"),
        ("fig5_tricm_cross_specialty_shift.png", "Figure_8.png"),
    ]
    for src_name, dst_name in mapping:
        src = REPORTS / "figures" / src_name
        assert src.exists(), f"Missing {src}"
        shutil.copy2(src, FIG_OUT / dst_name)
    print("EXPORTED 8 STANDALONE 300-DPI FIGURES TO:", FIG_OUT)


if __name__ == "__main__":
    build_highlights()
    build_title_page()
    build_cover_letter()
    export_standalone_figures()
