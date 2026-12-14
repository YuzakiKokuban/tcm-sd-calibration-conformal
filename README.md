# TCM-SD Calibration & Conformal Prediction Lab

Official reproducible code, pre-unblinding SHA-256 lock manifests, publication figures, and frozen aggregate evaluation outputs for:

> **Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Prediction Uncertainty, and Rare-Syndrome Coverage**  
> Xilai Li¹ (ORCID: [0009-0003-9781-6507](https://orcid.org/0009-0003-9781-6507)), Yue Wang¹\*  
> ¹ School of Nursing, Anhui University of Chinese Medicine, Hefei 230012, China  
> \* Corresponding author: `wy588@ahtcm.edu.cn`

---

## Overview

This repository provides a **leakage-controlled, offline single-GPU (16 GB VRAM)** evaluation framework for 148-class Traditional Chinese Medicine (TCM) syndrome differentiation on the public TCM-SD benchmark (`n = 54,152`) and exploratory cross-specialty shift probing on TriCM-DF (`n = 3,482`):

1. **Transitive Connected-Component Quarantine:** Builds an undirected graph over NFKC-normalized `user_id` and `chief_complaint + description` keys to permanently quarantine `2,509` development records linked to the official test set (`n = 5,486`; `5,147` connected groups; **0 active development overlap**).
2. **Three Model Families with Zero Truncation:**
   - **Sparse Linear Classifiers:** Character 1–3 gram TF-IDF + `LinearSVC` / `SGD Logistic`
   - **Zero-Truncation Bidirectional Encoder (~100M):** `hfl/chinese-roberta-wwm-ext` with sliding-window chunk pooling (`window = 512`, `stride = 384`, `126`-content-token overlap excluding `[CLS]`/`[SEP]`, 0 truncated records)
   - **Homologous Quantized LLMs (0.8B–9B):** 4-bit NF4 + LoRA `Qwen3.5-0.8B / 2B / 4B / 9B` (`max_sequence_length = 3,072`, 0 truncated records)
3. **Strictly Disjoint Dual Calibration & Split Conformal Prediction (`α = 0.10`):**
   - Independent scalar temperature scaling (`calibration_temperature`, `n = 2,852`)
   - Split conformal prediction (`THR`, `APS`, `RAPS`; `calibration_conformal`, `n = 2,865`) audited across four training-frequency strata (`1–20`, `21–100`, `101–500`, `501+`)
4. **Pre-Unblinding SHA-256 Lock Gate & Post-Hoc Safety Audits:** All 10 candidate model bundles were sealed via SHA-256 before obtaining labelled `test.json`, evaluated with 2,000-replicate connected-group paired bootstrap and Holm–Bonferroni correction, followed by post-hoc audits of high-confidence disagreements, directional confusions, confidence-ranked selective review, and 30-seed randomization stability.

---

## Headline Official Test Results (`n = 5,486`; `5,147` Connected Groups)

| Model (`+detection`, Zero Truncation) | Acc (%) | Macro-F1 (%) | Cal. NLL | Cal. ECE | THR Size | RAPS (rand) Size | Rare (1–20) RAPS Cov (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF + LinearSVC` | 84.40 | 54.07 | 0.8088 | 0.0469 | 1.340 | 2.555 | 73.0 |
| `TF-IDF + SGD Logistic` | **84.41** | 54.85 | 0.6784 | 0.0353 | 1.310 | 1.952 | 58.2 |
| `RoBERTa-100M` (Sliding Window) | 83.41 | 49.19 | 0.6664 | 0.0204 | 1.391 | 2.207 | 64.8 |
| `Qwen3.5-0.8B` (NF4+LoRA) | 83.14 | 54.33 | 0.6739 | 0.0181 | 1.413 | — | — |
| `Qwen3.5-2B` (NF4+LoRA) | 82.14 | 51.16 | 0.6816 | **0.0123** | 1.461 | — | — |
| **`Qwen3.5-4B` (NF4+LoRA)** | 84.05 | **57.09** | **0.6597** | 0.0200 | 1.377 | **1.794** | 56.6 |
| **`Qwen3.5-9B` (NF4+LoRA)** | 83.67 | 56.46 | **0.6595** | 0.0176 | **1.301** | **1.795** | **59.8** |

### Key Clinical Safety Findings (`Qwen3.5-4B`)

- **Metric-Dependent Rankings:** `TF-IDF + SGD Logistic` led on top-1 accuracy (`84.41%`), whereas `Qwen3.5-4B` led on 148-class Macro-F1 (`57.09%`, `+2.24` percentage points over logistic regression, Holm-adjusted `p = 0.060`, inconclusive).
- **Calibration Reduces Overconfident Errors:** Independent temperature scaling reduced test ECE from `9.25%` to `2.00%` and lowered `≥95%`-confidence disagreements from `288/4,164` to `70/2,541` without altering top-1 predictions (`875` total errors).
- **Rare-Syndrome Coverage Gap:** Randomized RAPS achieved `90.78%` overall coverage (`4,980/5,486`, mean `1.79` candidates) but covered only `69/122` (`56.6%`, mean `2.62` candidates; `53.28%–58.20%` across 30 seeds) in the `1–20` lowest-frequency stratum.
- **Residual Errors Outside Simulated Review:** Referring the least confident `20%` (`1,097` records) flagged `523/875` overall errors (`59.8%`) and raised retained accuracy to `91.98%`, while leaving `352` errors (including `35` rare-syndrome cases) unflagged.
- **Cross-Specialty Shift (TriCM-DF, `n = 3,482`):** Frozen thresholds dropped to `16.1%–38.1%` zero-shot THR coverage (`25.47%` accuracy for `4B`), and target-domain recalibration restored `88.3%–90.8%` coverage only at `37.19–99.50` mean candidates.

---

## Repository Structure

```text
├── configs/                    # Training & evaluation JSON configurations
├── docs/                       # Study protocol, pre-registration, and statistical analysis plan
├── experiments/classifier/     # Training, calibration, conformal, Stage 3/4 eval & figure scripts
├── reports/
│   ├── figures/                # Final 300-DPI publication figures (Figure_1–6, Figure_S1–S4)
│   ├── frozen_aggregates/      # Pure aggregate JSON outputs, 148-class summary & SHA-256 lock manifest
│   ├── PAPER_TABLES.md         # Verified publication summary tables
│   └── TRIPOD_AI_CHECKLIST.md  # BMJ 2024 TRIPOD+AI reporting checklist
├── src/tcm_sd_lab/             # Core Python package (data splits, calibration, conformal, inference)
├── tests/                      # Automated unit tests
└── pyproject.toml
```

---

## Data Privacy & Acquisition

In strict compliance with dataset licenses and patient-privacy safeguards, **no raw clinical records, patient identifiers, or fine-tuned model weights are stored or redistributed in this repository**.

To reproduce experiments from scratch, obtain the public datasets directly from their original sources:
- **TCM-SD** (CC BY-NC-SA 4.0, Ren et al., CCL 2022): `Borororo/ZY-BERT` (commit `72a89518392ec28f5dc1c8ed252a6c127ca2145b`)
- **TriCM-DF** (Exploratory acupuncture shift probe): `Shutcm-TCME/TriCMDF`

---

## Running Unit Tests

```bash
pip install -e ".[test]"
pytest tests/
```

## License

Code in this repository is released under the **MIT License**. Source dataset licenses remain governed by their original release terms.
