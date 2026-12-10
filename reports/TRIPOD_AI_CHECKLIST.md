# TRIPOD+AI Reporting Checklist (Collins et al., *BMJ* 2024)

| Section / Topic | Item | Checklist Requirement | Reported In / Evidence |
| --- | :---: | --- | --- |
| **Title** | 1 | Identify study as developing/evaluating a prediction model, specify target population & outcome | Title & Abstract (`MANUSCRIPT_DRAFT_EN.md`): TCM syndrome differentiation, calibration & conformal prediction |
| **Abstract** | 2 | Structured summary of objectives, data, methods, key results, limitations | Abstract (`MANUSCRIPT_DRAFT_EN.md`) |
| **Background & Objectives** | 3a–3b | Clinical rationale, limitations of point-prediction TCM AI, explicit research questions & objectives | Introduction; `docs/RESEARCH_QUESTIONS.md` |
| **Source of Data** | 4a–4b | Study design, data sources, versions, licenses, dates & recruitment/provenance boundaries | Methods §2.1; TCM-SD (`CC BY-NC-SA 4.0`, commit `72a89518`); TriCM-DF disclosed as exploratory shift probe |
| **Participants / Records** | 5a–5d | Eligibility criteria, deduplication, quarantine, sample sizes across roles | Methods §2.1 & Table 1; 2,509 transitive test-connected records quarantined |
| **Outcome** | 6a–6c | Clear definition of reference outcome (148-class single-reference `norm_syndrome`) and limitations | Methods §2.1 & Limitations (single-label closed-set vs. compound syndromes) |
| **Predictors / Inputs** | 7a–7c | Input fields (`chief_complaint`, `description`, `detection`), formatting, zero-truncation handling | Methods §2.2; `reports/input_field_audit.md`; zero-truncation chunked pooling for RoBERTa |
| **Sample Size** | 8 | Justification of sample sizes across train, validation, dual calibration, and official test | Methods §2.1 & Table 1 (`34,526 / 5,914 / 2,852 / 2,865 / 5,486`) |
| **Missing Data & Leakage Control** | 9a–9c | Handling of empty fields, transitive connected-component deduplication, diagnostic-cue sensitivity | Methods §2.1 & §2.5; Table 5 (`clean_subset` n=4,637) |
| **Analytical Methods** | 10a–10g | Model architectures (TF-IDF, RoBERTa-100M, Qwen3.5 0.8B–9B), hyperparameters, independent temperature scaling, split conformal (`THR/APS/RAPS`), connected-group paired Bootstrap + Holm correction | Methods §2.3–2.5; `docs/SCI_PREREGISTRATION.md` |
| **Pre-Registration & Blinding** | 11 | Pre-unblinding SHA-256 lock manifest before accessing `test.json`, one-shot blind test | Methods §2.5; `pre_unblinding_lock_manifest.json` (`2026-12-10T03:31:40Z`) |
| **Performance Measures** | 12a–12b | Co-primary endpoints (Macro-F1, Calibrated NLL) + secondary (Acc, Top-3, ECE, AURC, stratum coverage, set size) | Methods §2.5; Tables 2–4; Figures 1–6 |
| **Subgroup / Shift Analyses** | 13 | Training-frequency strata (`1–20`, `21–100`, `101–500`, `501+`) & cross-specialty shift (`TriCM-DF`) | Results §3.4–3.5; Tables 4–5; Figures 4–5 |
| **Limitations** | 14 | Single public retrospective dataset, single-label assumption, offline triage metrics without prospective human-in-the-loop trial | Discussion §4.4 |
| **Implications & Clinical Safety** | 15 | Three-tier triage configuration (`THR → RAPS → APS-rand`), selective clinical review for TCM nursing/triage safety, single-GPU privacy-preserving deployment | Discussion §4.1–4.3 |
| **Open Science & Code** | 16 | Code availability, deterministic seeds, SHA-256 checksums, privacy redline (no raw patient text redistributed) | Declarations; `docs/DATA_POLICY.md` |
| **Ethics, Funding & AI Use** | 17–19 | Secondary analysis of de-identified public datasets (ethics waiver), conflict of interest, explicit Generative AI disclosure | Declarations; `docs/AI_USAGE_POLICY.md` |
