"""Fix overlapping footnotes and update page numbers in TRIPOD_AI_Checklist_IJMI.pdf for IJMI submission."""
from pathlib import Path
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "reports/ijmi_submission_revised/TRIPOD_AI_Checklist_IJMI.pdf"
DST = ROOT / "reports/ijmi_submission_final/TRIPOD_AI_Checklist_IJMI.pdf"


def main():
    doc = fitz.open(str(SRC))

    # Exact updated page references matching Manuscript_IJMI_Blinded.docx (15 pages)
    p1_entries = [
        (111.9, "1 (partial)"),       # 1 Title
        (137.8, "1"),                 # 2 Abstract
        (164.0, "2"),                 # 3a Background
        (184.6, "2, 11-12"),          # 3b Care pathway / users
        (200.7, "Unreported"),        # 3c Health inequalities
        (214.9, "2"),                 # 4 Objectives
        (250.2, "3, 12"),             # 5a Data sources
        (273.7, "Unreported"),        # 5b Dates
        (292.6, "3 (partial)"),       # 6a Setting
        (306.8, "3 (partial)"),       # 6b Eligibility
        (321.2, "N/A*"),              # 6c Treatments
        (339.9, "3-4 (partial)"),     # 7 Data prep
        (363.4, "3 (partial)"),       # 8a Outcome
        (387.0, "Unreported"),        # 8b Outcome assessors
        (401.4, "Unreported"),        # 8c Blind outcome
        (415.5, "3-4"),               # 9a Predictors choice
        (434.5, "3-4 (partial)"),     # 9b Predictors def
        (453.4, "Unreported"),        # 9c Predictor assessors
        (477.0, "3 (partial)"),       # 10 Sample size
        (496.2, "3 (partial)"),       # 11 Missing data
        (511.0, "3-5, Fig 1"),        # 12a Partitioning
        (530.0, "4"),                 # 12b Predictor handling
        (548.7, "4-5"),               # 12c Model building
        (572.2, "5 (partial)"),       # 12d Heterogeneity/clusters
        (595.8, "5-10"),              # 12e Measures & plots
        (614.7, "10-11 (partial)"),   # 12f Model updating/recal
        (633.7, "4-5"),               # 12g Calculation
        (652.4, "4-5"),               # 13 Class imbalance
        (666.8, "12 (partial)"),      # 14 Fairness
        (681.2, "4-5"),               # 15 Model output
    ]

    p2_entries = [
        (66.8, "3, 10-12"),           # 16 Train vs eval
        (85.5, "13"),                 # 17 Ethical approval
        (111.7, "13"),                # 18a Funding
        (125.8, "13"),                # 18b Conflicts
        (140.2, "5, 13 (partial)"),   # 18c Protocol
        (154.4, "Unreported"),        # 18d Registration
        (168.8, "13"),                # 18e Data sharing
        (181.5, "13"),                # 18f Code sharing
        (204.6, "Unreported"),        # 19 PPI
        (235.0, "3, Fig 1, Table S1"),# 20a Flow of participants
        (265.0, "3 (partial)"),       # 20b Characteristics
        (296.7, "Table S1 (partial)"),# 20c Dev vs eval dist
        (313.8, "3, Table S1"),       # 21 Participants per analysis
        (338.0, "4-5, 13 (partial)"), # 22 Model specification
        (363.2, "6-11, Figs 2-6"),    # 23a Performance & CIs
        (383.1, "Unreported"),        # 23b Cluster heterogeneity
        (397.3, "10-11, Table 4"),    # 24 Model updating results
        (423.4, "11-12"),             # 25 Interpretation
        (442.2, "12"),                # 26 Limitations
        (461.1, "11-12 (partial)"),   # 27a Poor/unavailable input
        (480.1, "11 (partial)"),      # 27b User interaction
        (499.3, "12"),                # 27c Next steps
    ]

    # Page 1: redact right column values only (x=530.5..575, y=108..693), keep table borders intact
    page1 = doc[0]
    for y, _ in p1_entries:
        page1.add_redact_annot(fitz.Rect(530.4, y - 1.0, 574.0, y + 10.2), fill=(1, 1, 1))
    page1.apply_redactions()
    for y, text in p1_entries:
        page1.insert_text((531.0, y + 7.5), text, fontsize=7.0, fontname="helv", color=(0.08, 0.15, 0.25))

    # Page 2: redact right column values AND the overlapping bottom footnote region
    page2 = doc[1]
    page2.add_redact_annot(fitz.Rect(530.4, 64.0, 574.0, 192.0), fill=(1, 1, 1))
    page2.add_redact_annot(fitz.Rect(530.4, 202.0, 574.0, 511.0), fill=(1, 1, 1))
    # Redact overlapping bottom area (y=734..772) cleanly
    page2.add_redact_annot(fitz.Rect(26.0, 734.0, 460.0, 773.0), fill=(1, 1, 1))
    page2.apply_redactions()

    for y, text in p2_entries:
        fs = 5.7 if len(text) >= 14 else (6.4 if len(text) >= 11 else 7.0)
        page2.insert_text((530.5, y + 7.2), text, fontsize=fs, fontname="helv", color=(0.08, 0.15, 0.25))

    # Re-insert clean study notes in open whitespace at y=605..625 (well above footnotes 4 & 5)
    page2.insert_text(
        (30.5, 605.0),
        "Notes: Page numbers refer to the blinded main manuscript (Manuscript_IJMI_Blinded.docx); Tables S1-S3 and Figures S1-S2 are in Supplementary_Material_IJMI.docx.",
        fontsize=7.5, fontname="helv", color=(0.15, 0.15, 0.15),
    )
    page2.insert_text(
        (30.5, 617.0),
        "* Item 6c: Treatment exposure was outside the encounter-level syndrome classification task. 'Partial' indicates that selected sub-elements are reported.",
        fontsize=7.5, fontname="helv", color=(0.15, 0.15, 0.15),
    )

    # Restore original BMJ footnotes 4 & 5 cleanly at y=745..757 with zero overlap
    page2.insert_text(
        (30.5, 745.0),
        "4 This relates to the analysis code, for example, any data cleaning, feature engineering, model building, evaluation.",
        fontsize=7.5, fontname="tiro", color=(0, 0, 0),
    )
    page2.insert_text(
        (30.5, 757.0),
        "5 This relates to the code to implement the model to get estimates of risk for a new individual.",
        fontsize=7.5, fontname="tiro", color=(0, 0, 0),
    )

    doc.save(str(DST))
    print("SAVED FIXED TRIPOD+AI PDF:", DST)


if __name__ == "__main__":
    main()
