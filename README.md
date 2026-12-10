# TCM-SD Calibration & Conformal Prediction Lab

Official reproducible code, pre-registration manifests, and frozen aggregate evaluation results for:

> **Beyond Accuracy in Traditional Chinese Medicine Syndrome Differentiation: Probability Calibration, Adaptive Conformal Prediction, and Model Scaling**  
> Xilai Li¹ (ORCID: [0009-0003-9781-6507](https://orcid.org/0009-0003-9781-6507)), Yue Wang¹\*  
> ¹ School of Nursing, Anhui University of Chinese Medicine, Hefei 230012, China  
> \* Corresponding author: `wy588@ahtcm.edu.cn`

---

## Overview

This repository provides a **pre-registered, leakage-controlled, single-GPU (16 GB VRAM)** evaluation framework for 148-class Traditional Chinese Medicine (TCM) syndrome differentiation on the public TCM-SD benchmark (n = 54,152) and exploratory cross-specialty shift probing on TriCM-DF (n = 3,482):

1. **Transitive Connected-Component Quarantine:** Builds an undirected graph over normalized `user_id` and `chief_complaint + description` keys to permanently quarantine 2,509 development records connected to the official test set (n = 5,486; 5,147 connected groups; **0 active development overlap**).
2. **Three-Generation Model Comparison (Zero Truncation):**
   - **Gen 1 (Sparse Linear):** Character 1–3 gram TF-IDF + `LinearSVC` / `SGD Logistic`
   - **Gen 2 (Bidirectional Encoder, ~100M):** `hfl/chinese-roberta-wwm-ext` with sliding-window chunk pooling (`window=512`, `stride=384`, 0 truncated records)
   - **Gen 3 (Homologous Quantized LLMs):** 4-bit NF4 + LoRA `Qwen3.5-0.8B / 2B / 4B / 9B` (`max_sequence_length=3,072`, 0 truncated records)
3. **Strictly Disjoint Dual Calibration & Adaptive Conformal Prediction (α = 0.10):**
   - Independent scalar temperature scaling (`calibration_temperature`, n = 2,852)
   - Split conformal prediction (`THR`, `APS`, `RAPS`; `calibration_conformal`, n = 2,865) across four training-frequency strata (`1–20`, `21–100`, `101–500`, `501+`)
4. **Pre-Registered One-Shot Blind Testing:** All 10 candidate model bundles sealed by SHA-256 prior to fetching labelled `test.json`, evaluated via 2,000-replicate connected-group paired bootstrap with Holm-Bonferroni correction.

---

## Headline Official Blind Test Results (n = 5,486; 5,147 Connected Groups)

| Model (`+detection`, Zero Truncation) | Acc (%) | Macro-F1 (%) | Cal. NLL | Cal. ECE | THR Size | RAPS (rand) Size | Rare (1–20) RAPS Cov (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF + LinearSVC` | 84.40 | 54.07 | 0.8088 | 0.0469 | 1.340 | 2.555 | 73.0 |
| `TF-IDF + SGD Logistic` | **84.41** | 54.85 | 0.6784 | 0.0353 | 1.310 | 1.952 | 58.2 |
| `RoBERTa-100M` (Sliding Window) | 83.41 | 49.19 | 0.6664 | 0.0204 | 1.391 | 2.207 | 64.8 |
| `Qwen3.5-0.8B` (NF4+LoRA) | 83.14 | 54.33 | 0.6739 | 0.0181 | 1.413 | — | — |
| `Qwen3.5-2B` (NF4+LoRA) | 82.14 | 51.16 | 0.6816 | **0.0123** | 1.461 | — | — |
| **`Qwen3.5-4B` (NF4+LoRA)** | 84.05 | **57.09** | **0.6597** | 0.0200 | 1.377 | **1.794** | 56.6 |
| **`Qwen3.5-9B` (NF4+LoRA)** | 83.67 | 56.46 | **0.6595** | 0.0176 | **1.301** | **1.795** | **59.8** |

---

## Repository Structure

```text
├── configs/                    # Training & evaluation JSON configurations
├── docs/                       # Protocol, research questions, and execution plans
├── experiments/classifier/     # Training, calibration, conformal, Stage 3/4 eval & figure scripts
├── reports/
│   ├── figures/                # 300-DPI publication figures (EN)
│   ├── frozen_aggregates/      # Pure aggregate JSON/CSV outputs & SHA-256 lock manifests
│   └── TRIPOD_AI_CHECKLIST.md  # TRIPOD+AI reporting compliance checklist
├── src/tcm_sd_lab/             # Core package (deduplication, calibration, conformal, encoder)
├── tests/                      # Unit tests (pytest)
└── pyproject.toml
```

---

## Data Privacy & Acquisition

In strict compliance with dataset licenses and patient-privacy safeguards, **no raw clinical records or patient identifiers are stored or redistributed in this repository**.

To reproduce experiments from scratch, please obtain the public datasets directly from their original authors:
- **TCM-SD** (CC BY-NC-SA 4.0, Ren et al., CCL 2022): `Borororo/ZY-BERT` (commit `72a89518392ec28f5dc1c8ed252a6c127ca2145b`)
- **TriCM-DF** (Exploratory acupuncture shift probe): `Shutcm-TCME/TriCMDF`

---

## Running Unit Tests

```bash
pip install -e .
pytest tests/
```

## License

Code in this repository is released under the **MIT License**. Dataset licenses remain governed by their original release terms.
