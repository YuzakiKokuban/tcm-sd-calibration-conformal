"""Build complete, verbatim 52-item BMJ 2024 TRIPOD+AI Checklist from scratch (Markdown, Word .docx, and vector .pdf)."""
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PKG = REPORTS / "ijmi_submission_final"
PKG.mkdir(parents=True, exist_ok=True)

# Complete verbatim 52 sub-items from TRIPOD+AI Checklist (Version 11-January-2024; Collins et al., BMJ 2024;385:e078378)
# Mapped accurately to Manuscript_IJMI_Blinded.docx (pp. 1-15) and Supplementary_Material_IJMI.docx (Tables S1-S3, Figs S1-S2).
TRIPOD_ITEMS = [
    ("SECTION", "TITLE"),
    ("Title", "1", "D;E",
     "Identify the study as developing or evaluating the performance of a multivariable prediction model, the target population, and the outcome to be predicted.",
     "p. 1 (Title & Abstract): Identifies development and evaluation of probability calibration, adaptive conformal prediction, and model scaling for Traditional Chinese Medicine (TCM) syndrome differentiation across clinical encounter notes."),

    ("SECTION", "ABSTRACT"),
    ("Abstract", "2", "D;E",
     "See TRIPOD+AI for Abstracts checklist.",
     "p. 1 (Abstract, 283 words): Structured into Background and Objective, Methods, Results, and Conclusions; reports dataset sizes, leakage quarantine (2,509 excluded records), SHA-256 lock, co-primary endpoints with Holm-adjusted p values, rare-stratum undercoverage (56.6%–59.8%), and cross-specialty transfer."),

    ("SECTION", "INTRODUCTION"),
    ("Background", "3a", "D;E",
     "Explain the healthcare context (including whether diagnostic or prognostic) and rationale for developing or evaluating the prediction model, including references to existing models.",
     "p. 2 (§1, paras 1–3): Explains encounter-level diagnostic TCM syndrome differentiation, clinical risks of uncalibrated forced top-1 outputs, and methodological gaps across prior encoders, medical LLMs, and graph models [1–25]."),
    ("Background", "3b", "D;E",
     "Describe the target population and the intended purpose of the prediction model in the context of the care pathway, including its intended users (e.g., healthcare professionals, patients, public).",
     "p. 2 (§1, para 1) & pp. 11–12 (§4.2): Intended as an offline-evaluated candidate-set decision-support aid for TCM physicians and specialist triage/nursing staff conducting syndrome-differentiation-based review."),
    ("Background", "3c", "D;E",
     "Describe any known health inequalities between sociodemographic groups.",
     "p. 12 (§4.4, Limitations): Explicitly notes that sociodemographic variables (age, sex, socioeconomic status) were not released in the public de-identified TCM-SD and TriCM-DF corpora, preventing subgroup inequality analysis."),
    ("Objectives", "4", "D;E",
     "Specify the study objectives, including whether the study describes the development or validation of a prediction model (or both).",
     "p. 2 (§1, para 4): Specifies both model development and locked blind evaluation across three prespecified aims (post-training calibration & input completeness, three-generation paradigm/scaling comparison, and stratified conformal & cross-specialty evaluation)."),

    ("SECTION", "METHODS"),
    ("Data", "5a", "D;E",
     "Describe the sources of data separately for the development and evaluation datasets (e.g., randomised trial, cohort, routine care or registry data), the rationale for using these data, and representativeness of the data.",
     "p. 3 (§2.1), p. 12 (§4.4), & Table S1: Separately describes the retrospective public TCM-SD corpus (n = 54,152; CC BY-NC-SA 4.0, commit 72a89518) used for development and locked official testing, and the external acupuncture corpus TriCM-DF (n = 3,482) used strictly as an exploratory cross-specialty shift probe."),
    ("Data", "5b", "D;E",
     "Specify the dates of the collected participant data, including start and end of participant accrual; and, if applicable, end of follow-up.",
     "Not available in source release (p. 3, §2.1): Exact hospital accrual dates were stripped in the publicly released de-identified TCM-SD and TriCM-DF datasets; cross-sectional encounter classification involves no longitudinal follow-up."),
    ("Participants", "6a", "D;E",
     "Specify key elements of the study setting (e.g., primary care, secondary care, general population) including the number and location of centres.",
     "p. 3 (§2.1) & p. 12 (§4.4): Retrospective Chinese TCM clinical encounter records (TCM-SD) and specialty acupuncture experiential cases (TriCM-DF); centre identifiers were de-identified by the original dataset authors [1]."),
    ("Participants", "6b", "D;E",
     "Describe the eligibility criteria for study participants.",
     "p. 3 (§2.1) & Table S1: Included all 54,152 TCM-SD records mapped to the 148 normalized syndromes and 3,482 TriCM-DF acupuncture records mapped to the same 148-class label space; 2,509 test-linked development records were quarantined."),
    ("Participants", "6c", "D;E",
     "Give details of any treatments received, and how they were handled during model development or evaluation, if relevant.",
     "Not applicable (p. 3, §2.1–2.2): Diagnostic syndrome classification is performed from pre-prescription clinical encounter notes (chief complaint, history, and inspection/tongue–pulse examination findings); treatment data were not model inputs."),
    ("Data preparation", "7", "D;E",
     "Describe any data pre-processing and quality checking, including whether this was similar across relevant sociodemographic groups.",
     "pp. 3–4 (§2.1–2.2), Fig. 1, & Table S1: Details NFKC normalization, whitespace stripping, undirected connected-component deduplication over user_id and history keys, tokenization length auditing, and zero-truncation encoding. Sociodemographic variables were unavailable."),
    ("Outcome", "8a", "D;E",
     "Clearly define the outcome that is being predicted and the time horizon, including how and when assessed, the rationale for choosing this outcome, and whether the method of outcome assessment is consistent across sociodemographic groups.",
     "p. 3 (§2.1) & p. 12 (§4.4): Encounter-level single-reference normalized TCM syndrome label (norm_syndrome, 148 closed-set categories) recorded in the source clinical benchmark (no future prognostic horizon)."),
    ("Outcome", "8b", "D;E",
     "If outcome assessment requires subjective interpretation, describe the qualifications and demographic characteristics of the outcome assessors.",
     "Not available in source release (p. 3, §2.1 & p. 12, §4.4): Reference syndromes derive from routine clinical documentation normalized by Ren et al. [1]; individual practitioner demographics were not released, and inter-practitioner variability is noted in §4.4."),
    ("Outcome", "8c", "D;E",
     "Report any actions to blind assessment of the outcome to be predicted.",
     "p. 5 (§2.5) & Table S3: Reference labels in retrospective EHR notes were recorded during routine care; to verify that explicit post-diagnostic phrases inside input notes did not inflate results, a prespecified sensitivity analysis excluded all 849 cue-containing test records (p. 10, §3.5; Table S3)."),
    ("Predictors", "9a", "D",
     "Describe the choice of initial predictors (e.g., literature, previous models, all available predictors) and any pre-selection of predictors before model building.",
     "pp. 3–4 (§2.1–2.2): All three clinical text fields prior to syndrome labeling—chief_complaint, description, and detection—were selected, alongside prespecified Family F3 ablations omitting detection."),
    ("Predictors", "9b", "D;E",
     "Clearly define all predictors, including how and when they were measured (and any actions to blind assessment of predictors for the outcome and other predictors).",
     "pp. 3–4 (§2.1–2.2) & Table S1: Defines chief_complaint, description (medical history), and detection (inspection, tongue/pulse, and physical examination; 99.99% non-empty, median 132 characters), concatenated without reference labels."),
    ("Predictors", "9c", "D;E",
     "If predictor measurement requires subjective interpretation, describe the qualifications and demographic characteristics of the predictor assessors.",
     "Not available in source release: Clinical notes and tongue/pulse observations were documented by attending TCM clinicians in the de-identified source datasets without clinician-level demographic metadata."),
    ("Sample size", "10", "D;E",
     "Explain how the study size was arrived at (separately for development and evaluation), and justify that the study size was sufficient to answer the research question. Include details of any sample size calculation.",
     "p. 3 (§2.1), p. 5 (§2.5), & Table S1: Used the full benchmark census (34,526 train; 5,914 validation; 2,852 temperature calibration; 2,865 conformal calibration [order statistic k = 2,580 for α = 0.10]; 5,486 official test across 5,147 connected groups), with precision quantified via 2,000-replicate group bootstrap 95% CIs."),
    ("Missing data", "11", "D;E",
     "Describe how missing data were handled. Provide reasons for omitting any data.",
     "p. 3 (§2.1) & Table S1: Records had 99.99% non-empty detection fields; empty strings were retained as-is without imputation, and the only omitted records were the 2,509 quarantined test-connected development records excluded to prevent leakage."),
    ("Analytical methods", "12a", "D",
     "Describe how the data were used (e.g., for development and evaluation of model performance) in the analysis, including whether the data were partitioned, considering any sample size requirements.",
     "pp. 3–5 (§2.1, §2.4–2.5), Fig. 1, & Table S1: Connected-group deterministic partitioning into four disjoint development roles (train, validation, temperature calibration, conformal calibration), permanent quarantine of test-linked records, and one-shot evaluation on official test.json."),
    ("Analytical methods", "12b", "D",
     "Depending on the type of model, describe how predictors were handled in the analyses (functional form, rescaling, transformation, or any standardisation).",
     "p. 4 (§2.2–2.3): Character 1–3 gram TF-IDF with sublinear term-frequency scaling (min_df = 2) for linear models; sliding-window tokenization (512/384, attention-masked mean pooling, zero truncation) for RoBERTa-100M; 3,072-token subword encoding (zero truncation) for Qwen3.5 LLMs."),
    ("Analytical methods", "12c", "D",
     "Specify the type of model, rationale, all model-building steps, including any hyperparameter tuning, and method for internal validation.",
     "p. 4 (§2.3): Specifies three model generations (LinearSVC / SGD Logistic; full-BF16 chinese-roberta-wwm-ext; 4-bit NF4+LoRA Qwen3.5-0.8B/2B/4B/9B), exact learning rates, batch sizes, schedules, and checkpoint/hyperparameter selection on validation (n = 5,914)."),
    ("Analytical methods", "12d", "D;E",
     "Describe if and how any heterogeneity in estimates of model parameter values and model performance was handled and quantified across clusters (e.g., hospitals, countries). See TRIPOD-Cluster for additional considerations.",
     "p. 5 (§2.5) & pp. 10–11 (§3.5): Hospital identifiers are absent in TCM-SD; patient/history clustering was accounted for via connected-group bootstrap resampling (5,147 groups), and cross-specialty heterogeneity was probed on TriCM-DF."),
    ("Analytical methods", "12e", "D;E",
     "Specify all measures and plots used (and their rationale) to evaluate model performance (e.g., discrimination, calibration, clinical utility) and, if relevant, to compare multiple models.",
     "pp. 4–5 (§2.4–2.5), Tables 1–4, & Figs. 2–6: Co-primary Macro-F1 and calibrated NLL; secondary top-1/top-3 accuracy, 15-bin ECE, AURC, offline review rate, conformal marginal and frequency-stratified coverage, mean set size, and Holm-adjusted paired group bootstrap CIs."),
    ("Analytical methods", "12f", "E",
     "Describe any model updating (e.g., recalibration) arising from the model evaluation, either overall or for particular sociodemographic groups or settings.",
     "pp. 4–5 (§2.4) & pp. 10–11 (§3.5, Table 4, Fig. S2): Describes independent scalar temperature scaling on TCM-SD and 50%-split target-domain temperature + conformal threshold recalibration under cross-specialty transfer to TriCM-DF."),
    ("Analytical methods", "12g", "E",
     "For model evaluation, describe how the model predictions were calculated (e.g., formula, code, object, application programming interface).",
     "pp. 4–5 (§2.3–2.4): Offline local inference via temperature-scaled softmax / decision functions and explicit split-conformal non-conformity formulas (THR, deterministic/randomized APS, and rank-penalized RAPS)."),
    ("Class imbalance", "13", "D;E",
     "If class imbalance methods were used, state why and how this was done, and any subsequent methods to recalibrate the model or the model predictions.",
     "p. 4 (§2.3) & p. 6 (§3.1, Table S2): Evaluated capped inverse-square-root class weighting (clip(sqrt(median/count), 0.5, 3.0), mean-normalized) on Qwen3.5-4B followed by independent temperature scaling, plus stratified conformal evaluation across four frequency tiers."),
    ("Fairness", "14", "D;E",
     "Describe any approaches that were used to address model fairness and their rationale.",
     "pp. 9–10 (§3.4) & p. 12 (§4.2, §4.4): Audited label-frequency equity across rare vs. common syndrome strata (revealing 56.6%–59.8% rare-stratum coverage despite ~90.8% marginal coverage); demographic fairness could not be assessed due to absent demographic metadata."),
    ("Model output", "15", "D",
     "Specify the output of the prediction model (e.g., probabilities, classification). Provide details and rationale for any classification and how the thresholds were identified.",
     "pp. 4–5 (§2.4): Outputs temperature-calibrated 148-class probability distributions and finite-sample conformal candidate sets C(x) calibrated at α = 0.10 (order statistic k = 2,580 on n = 2,865), flagging |C(x)| ≠ 1 for offline selective review."),
    ("Training versus evaluation", "16", "D;E",
     "Identify any differences between the development and evaluation data in healthcare setting, eligibility criteria, outcome, and predictors.",
     "p. 3 (§2.1) & pp. 10–11 (§3.5): Official test.json shares TCM-SD's clinical schema with zero patient/history overlap after quarantine; TriCM-DF differs in clinical specialty (acupuncture experiential notes), inducing severe zero-shot shift."),
    ("Ethical approval", "17", "D;E",
     "Name the institutional research board or ethics committee that approved the study and describe the participant-informed consent or the ethics committee waiver of informed consent.",
     "p. 13 (Declarations — Ethics and Consent): Secondary analysis of publicly available, de-identified datasets (TCM-SD, CC BY-NC-SA 4.0; TriCM-DF) with no participant recruitment or identifiable data access; institutional ethics review and informed consent were not required."),

    ("SECTION", "OPEN SCIENCE"),
    ("Funding", "18a", "D;E",
     "Give the source of funding and the role of the funders for the present study.",
     "p. 13 (Declarations — Funding) & Title Page: Reports that no specific external grant from public, commercial, or not-for-profit agencies funded this study."),
    ("Conflicts of interest", "18b", "D;E",
     "Declare any conflicts of interest and financial disclosures for all authors.",
     "p. 13 (Declarations — Competing Interests) & Title Page: Declares no competing financial or personal interests."),
    ("Protocol", "18c", "D;E",
     "Indicate where the study protocol can be accessed or state that a protocol was not prepared.",
     "p. 5 (§2.5) & p. 13 (Data and Code Availability): Prespecified statistical analysis plan, comparison families (F1–F3), and SHA-256 pre-unblinding lock manifest (pre_unblinding_lock_manifest.json) are archived in the public repository linked on the Title Page."),
    ("Registration", "18d", "D;E",
     "Provide registration information for the study, including register name and registration number, or state that the study was not registered.",
     "Not registered externally: This retrospective benchmark study was not registered in an external clinical trial registry; instead, all 10 candidate model bundles were cryptographically locked via SHA-256 checksums prior to accessing test labels (p. 5, §2.5)."),
    ("Data sharing", "18e", "D;E",
     "Provide details of the availability of the study data.",
     "p. 3 (§2.1) & p. 13 (Data and Code Availability): Source datasets are publicly available from their original authors (TCM-SD commit 72a89518; Shutcm-TCME/TriCMDF); raw records are not redistributed in compliance with license and privacy rules."),
    ("Code sharing", "18f", "D;E",
     "Provide details of the availability of the analytical code.",
     "p. 13 (Data and Code Availability) & Title Page: Full training, deduplication, calibration, conformal prediction, and bootstrap scripts are publicly released under the MIT License (URL on Title Page; anonymized in blinded manuscript)."),

    ("SECTION", "PATIENT & PUBLIC INVOLVEMENT"),
    ("Patient & Public Involvement", "19", "D;E",
     "Provide details of any patient and public involvement during the design, conduct, reporting, interpretation, or dissemination of the study or state no involvement.",
     "No patient or public involvement: Patients and members of the public were not involved in the design, conduct, or reporting of this retrospective methodological secondary analysis."),

    ("SECTION", "RESULTS"),
    ("Participants", "20a", "D;E",
     "Describe the flow of participants through the study, including the number of participants with and without the outcome and, if applicable, a summary of the follow-up time. A diagram may be helpful.",
     "p. 3 (§2.1), p. 4 (Fig. 1), & Table S1: Flowchart (Fig. 1) and Table S1 trace all 54,152 TCM-SD records through connected-component quarantine (2,509 excluded) into train (34,526), validation (5,914), dual calibration (2,852 / 2,865), and official test (5,486), plus 3,482 TriCM-DF records."),
    ("Participants", "20b", "D;E",
     "Report the characteristics overall and, where applicable, for each data source or setting, including the key dates, key predictors (including demographics), treatments received, sample size, number of outcome events, follow-up time, and amount of missing data. A table may be helpful. Report any differences across key demographic groups.",
     "p. 3 (§2.1), p. 4 (§2.2), & Table S1: Reports record counts, connected-group counts, active syndrome counts, field non-empty rate (99.99%), and token length distributions (>512-token rates across tokenizers). Demographics and dates were unavailable in the de-identified sources."),
    ("Participants", "20c", "E",
     "For model evaluation, show a comparison with the development data of the distribution of important predictors (demographics, predictors, and outcome).",
     "p. 3 (§2.1), p. 9 (Table 3), & Table S1: Documents class coverage across splits (148 classes in train and official test), four training-frequency strata distributions, and specialty shift in TriCM-DF."),
    ("Model development", "21", "D;E",
     "Specify the number of participants and outcome events in each analysis (e.g., for model development, hyperparameter tuning, model evaluation).",
     "p. 3 (§2.1), Tables 1–4, & Tables S1–S3: Explicitly reports exact sample sizes and connected-group counts for every analysis (train n = 34,526; val n = 5,914; cal-temp n = 2,852; cal-conf n = 2,865; official test n = 5,486 / clean subset n = 4,637; TriCM-DF n = 3,482)."),
    ("Model specification", "22", "D",
     "Provide details of the full prediction model (e.g., formula, code, object, application programming interface) to allow predictions in new individuals and to enable third-party evaluation and implementation, including any restrictions to access or re-use (e.g., freely available, proprietary).",
     "pp. 4–5 (§2.3–2.4), Table S2, & p. 13 (Data and Code Availability): Reports base open-weight model identifiers/revisions, LoRA/hyperparameter configurations, fitted temperature scalars T, conformal scoring equations, and open-source MIT inference/evaluation code."),
    ("Model performance", "23a", "D;E",
     "Report model performance estimates with confidence intervals, including for any key subgroups (e.g., sociodemographic). Consider plots to aid presentation.",
     "pp. 6–11 (§3.2–3.5), Tables 1–3, & Figs. 2–6: Reports overall metrics, 2,000-replicate connected-group bootstrap 95% CIs and Holm-adjusted p values (Table 2, Fig. 4), and frequency-stratified conformal coverage across four rarity tiers (Table 3, Figs. 5–6)."),
    ("Model performance", "23b", "D;E",
     "If examined, report results of any heterogeneity in model performance across clusters. See TRIPOD-Cluster for additional details.",
     "pp. 10–11 (§3.5), Table 4, & Fig. S2: Centre clusters are absent in TCM-SD; cross-specialty heterogeneity on TriCM-DF acupuncture notes is reported in full."),
    ("Model updating", "24", "E",
     "Report the results from any model updating, including the updated model and subsequent performance.",
     "p. 6 (§3.1, Table S2, Fig. S1) & pp. 10–11 (§3.5, Table 4, Fig. S2): Reports pre- vs. post-temperature-scaling NLL and ECE across neural models, and before/after 50%-split target-domain recalibration on TriCM-DF."),

    ("SECTION", "DISCUSSION"),
    ("Interpretation", "25", "D;E",
     "Give an overall interpretation of the main results, including issues of fairness in the context of the objectives and previous studies.",
     "pp. 11–12 (§4.1–4.3): Interprets metric-dependent model rankings, leakage-quarantine reconciliation with prior TCM-SD studies [1, 8], raw neural overconfidence, and rare-syndrome undercoverage equity risks."),
    ("Limitations", "26", "D;E",
     "Discuss any limitations of the study (such as a non-representative sample, sample size, overfitting, missing data) and their effects on any biases, statistical uncertainty, and generalizability.",
     "p. 12 (§4.4): Discusses four explicit limitations: single-label closed-set retrospective schema vs. compound syndromes, absent demographic metadata for subgroup fairness, exploratory status and wide recalibrated sets on TriCM-DF, and offline simulation of review rates."),
    ("Usability of the model in the context of current care", "27a", "D",
     "Describe how poor quality or unavailable input data (e.g., predictor values) should be assessed and handled when implementing the prediction model.",
     "p. 8 (§3.3) & p. 12 (§4.3): Quantifies performance degradation when clinical examination findings (detection) are omitted or truncated (Family F3) and recommends structured capture of complete four-diagnosis notes without 512-token truncation."),
    ("Usability of the model in the context of current care", "27b", "D",
     "Specify whether users will be required to interact in the handling of the input data or use of the model, and what level of expertise is required of users.",
     "pp. 11–12 (§4.2): Describes human-in-the-loop review by qualified TCM physicians or specialist nurses when multi-syndrome conformal candidate sets (|C(x)| > 1) flag diagnostic ambiguity, noting that singleton sets also remain subject to clinical judgment."),
    ("Usability of the model in the context of current care", "27c", "D;E",
     "Discuss any next steps for future research, with a specific view to applicability and generalizability of the model.",
     "pp. 11–12 (§4.1, §4.4, §5): Recommends prospective human-in-the-loop clinical workflow trials measuring review time, automation bias, and rare-syndrome miss rates, target-specialty fine-tuning, and leakage-controlled integration of external etiology–pathogenesis graphs."),
]


def set_cell_borders(cell, top="6", bottom="6", left="none", right="none", color="CCCCCC"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if val and val != "none":
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(val))
            el.set(qn("w:color"), color)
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


def set_cell_margins(cell, top=70, bottom=70, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_run(run, size=8.5, bold=False, italic=False, color=(25, 25, 25)):
    run.font.name = "Times New Roman"
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color)


def write_markdown():
    lines = [
        "# TRIPOD+AI Reporting Checklist (Collins et al., *BMJ* 2024;385:e078378)",
        "",
        "**Manuscript Title:** Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Adaptive Conformal Prediction, and Model Scaling",
        "",
        "*Note: Page numbers refer to the double-anonymized main manuscript (`Manuscript_IJMI_Blinded.docx`); Supplementary Tables S1–S3 and Supplementary Figures S1–S2 are in `Supplementary_Material_IJMI.docx`. D = development only; E = evaluation only; D;E = applicable to both.*",
        "",
        "| Section / Topic | Item | D/E | Official TRIPOD+AI Checklist Item | Reported Location & Manuscript Evidence |",
        "| --- | :---: | :---: | --- | --- |",
    ]
    for row in TRIPOD_ITEMS:
        if row[0] == "SECTION":
            lines.append(f"| **{row[1]}** | | | | |")
        else:
            topic, item, de, req, evid = row
            lines.append(f"| {topic} | **{item}** | {de} | {req} | {evid} |")
    (REPORTS / "TRIPOD_AI_CHECKLIST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("UPDATED MARKDOWN:", REPORTS / "TRIPOD_AI_CHECKLIST.md")


def build_docx():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.6)
        sec.bottom_margin = Inches(0.6)
        sec.left_margin = Inches(0.6)
        sec.right_margin = Inches(0.6)

    # Title block
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run("TRIPOD+AI Reporting Checklist")
    set_run(r, size=14.5, bold=True, color=(15, 41, 66))

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(4)
    r1 = p_sub.add_run("Manuscript: ")
    set_run(r1, size=9.5, bold=True, color=(30, 30, 30))
    r2 = p_sub.add_run("Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Adaptive Conformal Prediction, and Model Scaling")
    set_run(r2, size=9.5, italic=True, color=(30, 30, 30))

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_after = Pt(8)
    rn = p_note.add_run(
        "Checklist source: Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378 (Version 11-January-2024, all 27 items / 52 sub-items). "
        "Page references correspond to Manuscript_IJMI_Blinded.docx; Tables S1–S3 and Figures S1–S2 appear in Supplementary_Material_IJMI.docx. "
        "D = development; E = evaluation; D;E = both."
    )
    set_run(rn, size=8.2, color=(70, 70, 70))

    col_widths = [Inches(1.05), Inches(0.42), Inches(0.43), Inches(2.55), Inches(2.85)]
    table = doc.add_table(rows=1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Header row
    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    headers = ["Topic", "Item", "Type", "TRIPOD+AI Checklist Requirement", "Reported Page, Section & Evidence"]
    for idx, text in enumerate(headers):
        cell = hdr.cells[idx]
        cell.width = col_widths[idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "0F2942")
        set_cell_borders(cell, top="12", bottom="12", color="0F2942")
        set_cell_margins(cell, top=85, bottom=85, left=80, right=80)
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx in (1, 2) else WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        run = cp.add_run(text)
        set_run(run, size=8.5, bold=True, color=(255, 255, 255))

    stripe = False
    for entry in TRIPOD_ITEMS:
        row = table.add_row()
        rPr_tr = row._tr.get_or_add_trPr()
        rPr_tr.append(OxmlElement("w:cantSplit"))

        if entry[0] == "SECTION":
            sec_title = entry[1]
            merged = row.cells[0].merge(row.cells[4])
            merged.width = sum(col_widths, Inches(0))
            set_cell_shading(merged, "DCE6F1")
            set_cell_borders(merged, top="8", bottom="8", color="8EA9DB")
            set_cell_margins(merged, top=55, bottom=55, left=80, right=80)
            cp = merged.paragraphs[0]
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.keep_with_next = True
            run = cp.add_run(sec_title)
            set_run(run, size=8.5, bold=True, color=(15, 41, 66))
            stripe = False
        else:
            topic, item_id, de_type, req_txt, evid_txt = entry
            bg = "F8FAFC" if stripe else "FFFFFF"
            stripe = not stripe
            vals = [topic, item_id, de_type, req_txt, evid_txt]
            for idx, val in enumerate(vals):
                cell = row.cells[idx]
                cell.width = col_widths[idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                set_cell_shading(cell, bg)
                set_cell_borders(cell, top="4", bottom="4", color="D9E1E8")
                set_cell_margins(cell, top=65, bottom=65, left=75, right=75)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx in (1, 2) else WD_ALIGN_PARAGRAPH.LEFT
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                cp.paragraph_format.line_spacing = 1.15
                if idx == 4 and ":" in val:
                    loc, rest = val.split(":", 1)
                    r_loc = cp.add_run(loc + ":")
                    set_run(r_loc, size=8.2, bold=True, color=(15, 41, 66))
                    r_rest = cp.add_run(rest)
                    set_run(r_rest, size=8.2, color=(30, 30, 30))
                else:
                    r = cp.add_run(val)
                    set_run(r, size=8.2, bold=(idx == 1), color=(25, 25, 25))

    out_docx = PKG / "TRIPOD_AI_Checklist_IJMI.docx"
    doc.save(str(out_docx))
    print("SAVED DOCX:", out_docx)


if __name__ == "__main__":
    write_markdown()
    build_docx()
