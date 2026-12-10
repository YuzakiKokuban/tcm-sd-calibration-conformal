# Publication Tables (Verified Against Frozen Stage 3 & Stage 4 Aggregates)

> All numeric values below are extracted directly from `reports/frozen_aggregates/official_test_results.json` (`n = 5,486`, `5,147` connected groups, zero leakage) and `reports/frozen_aggregates/stage3_tricm_shift_probe.json` (`n = 3,482`).

---

## Table 1. Frozen Dataset Partitioning, Leakage Quarantine, and Input Tokenization Audit

| Dataset / Role | Records ($n$) | Connected Groups | Reference Classes | Purpose & Boundary |
| --- | ---: | ---: | ---: | --- |
| **TCM-SD (Primary Benchmark, CC BY-NC-SA 4.0, commit `72a89518`)** | **54,152** | — | **148** | Single-reference closed-set TCM syndrome differentiation |
| ↳ `train` | 34,526 | 32,002 | 148 | Model parameter fitting (`>512` tokens: 6.8% Qwen / 14.0% RoBERTa) |
| ↳ `validation` | 5,914 | 5,334 | 141 | Hyperparameter & checkpoint selection (Macro-F1, tie-break raw NLL) |
| ↳ `calibration_temperature` | 2,852 | 2,667 | 123 | Independent scalar temperature $T$ fitting & RAPS $(k_{\text{reg}}, \lambda)$ tuning |
| ↳ `calibration_conformal` | 2,865 | 2,667 | 130 | Independent finite-sample split-conformal quantile $\hat{q}$ ($\alpha=0.10$) |
| ↳ `quarantined` | 2,509 | — | — | Transitive user/history overlap with Official Test; permanently excluded |
| ↳ `official_test` (`test.json`) | 5,486 | 5,147 | 148* | One-shot blind test after SHA-256 lock (`0` user/history overlap with active dev) |
| **TriCM-DF (Exploratory Probe, `Shutcm-TCME/TriCMDF`)** | **3,482** | — | Mapped to 148 | Author-declared acupuncture experiential records; cross-specialty shift & recalibration probe only (not clinical gold-standard test) |

---

## Table 2. Official Blind Test Performance Across Three Model Paradigms, Homologous Scaling, and Input Ablations ($n = 5,486$)

| Paradigm / Model (Input Protocol) | Acc (%) | Macro-F1 (%) | Top-3 (%) | Cal. NLL | Cal. ECE | AURC | THR Cov (%) | THR Set Size | Review Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empirical Prior | 16.82 | 0.19 | 42.44 | 3.3738 | 0.0016 | — | 89.96 | 40.000 | — |
| **Gen 1: Sparse Linear (`cc+desc+detection`)** | | | | | | | | | |
| TF-IDF + LinearSVC | 84.40 | 54.07 | 94.39 | 0.8088 | 0.0469 | 0.0377 | 91.49 | 1.340 | 22.2 |
| TF-IDF + SGD Logistic | **84.41** | 54.85 | **94.71** | 0.6784 | 0.0353 | 0.0383 | 91.14 | 1.310 | 22.3 |
| **Gen 2: ~100M Bidirectional Encoder (`+detection`, Zero-Trunc. Chunked)** | | | | | | | | | |
| `chinese-roberta-wwm-ext` | 83.41 | 49.19 | 93.78 | 0.6664 | 0.0204 | 0.0436 | 90.47 | 1.391 | 27.0 |
| **Gen 3: Homologous Quantized LLMs (`+detection`, 3072 Zero-Trunc.)** | | | | | | | | | |
| `Qwen3.5-0.8B` (NF4+LoRA) | 83.14 | 54.33 | 93.62 | 0.6739 | 0.0181 | 0.0456 | 90.48 | 1.413 | 29.8 |
| `Qwen3.5-2B` (NF4+LoRA) | 82.14 | 51.16 | 93.31 | 0.6816 | **0.0123** | 0.0470 | 90.78 | 1.461 | 32.3 |
| **`Qwen3.5-4B` (NF4+LoRA)** | 84.05 | **57.09** | 93.97 | **0.6597** | 0.0200 | 0.0462 | 90.76 | 1.377 | 27.8 |
| **`Qwen3.5-9B` (NF4+LoRA)** | 83.67 | 56.46 | 93.97 | **0.6595** | 0.0176 | 0.0443 | 90.21 | **1.301** | 23.6 |
| **Family F3 Ablations (Without `detection`)** | | | | | | | | | |
| TF-IDF + LinearSVC (`cc+desc`) | 82.90 | 52.61 | 93.95 | 0.8930 | 0.0549 | — | 91.36 | 1.451 | — |
| TF-IDF + SGD Logistic (`cc+desc`) | 82.57 | 52.89 | 93.89 | 0.7489 | 0.0377 | — | 90.67 | 1.380 | — |
| `Qwen3.5-4B` (`cc+desc`, 512) | 80.97 | 52.65 | 93.35 | 0.7457 | 0.0203 | — | 91.62 | 1.631 | — |

---

## Table 3. Pre-Registered Connected-Group Paired Bootstrap Comparisons with Holm-Bonferroni Correction (Official Test, 2,000 Replicates, 5,147 Groups)

| Family & Comparison (Candidate − Reference) | ΔAccuracy (95% CI, $p_{\text{Holm}}$) | ΔMacro-F1 (95% CI, $p_{\text{Holm}}$) | ΔCalibrated NLL (95% CI, $p_{\text{Holm}}$) |
| --- | --- | --- | --- |
| **F1: Model Paradigms (`+detection`)** | | | |
| `Qwen3.5-4B` − `LinearSVC` | −0.35% [−1.08%, +0.44%] ($p=0.746$) | **+3.02% [+0.71%, +5.56%] ($p=0.028$)** | **−0.1491 [−0.1776, −0.1197] ($p=0.003$)** |
| `Qwen3.5-4B` − `SGD Logistic` | −0.36% [−1.10%, +0.41%] ($p=0.746$) | +2.24% [−0.10%, +5.01%] ($p=0.060$) | −0.0187 [−0.0424, +0.0050] ($p=0.242$) |
| `Qwen3.5-4B` − `RoBERTa-100M` | +0.64% [−0.11%, +1.41%] ($p=0.297$) | **+7.90% [+4.59%, +10.14%] ($p=0.003$)** | −0.0067 [−0.0285, +0.0145] ($p=0.541$) |
| **F2: Homologous Scaling (`+detection`, 3072)** | | | |
| `Qwen3.5-2B` − `0.8B` | −1.00% [−1.75%, −0.29%] ($p=0.028$) | −3.17% [−5.13%, −0.76%] ($p=0.022$) | +0.0077 [−0.0096, +0.0247] ($p=0.776$) |
| `Qwen3.5-4B` − `2B` | **+1.91% [+1.18%, +2.69%] ($p=0.003$)** | **+5.92% [+3.32%, +7.59%] ($p=0.003$)** | −0.0218 [−0.0397, −0.0030] ($p=0.072$) |
| `Qwen3.5-9B` − `4B` | −0.38% [−1.01%, +0.25%] ($p=0.254$) | −0.62% [−2.38%, +1.45%] ($p=0.557$) | −0.0003 [−0.0158, +0.0162] ($p=0.992$) |
| **F3: Input Completeness Ablation** | | | |
| `4B (det+3072)` − `4B (cc+desc 512)` | **+3.08% [+2.32%, +3.87%] ($p=0.003$)** | **+4.44% [+2.28%, +6.95%] ($p=0.003$)** | **−0.0859 [−0.1068, −0.0652] ($p=0.003$)** |
| `LinearSVC (+det)` − `(cc+desc)` | **+1.49% [+0.98%, +2.00%] ($p=0.003$)** | **+1.45% [+0.31%, +2.61%] ($p=0.011$)** | **−0.0841 [−0.1004, −0.0693] ($p=0.003$)** |
| `SGD LR (+det)` − `(cc+desc)` | **+1.84% [+1.37%, +2.35%] ($p=0.003$)** | **+1.95% [+0.81%, +3.10%] ($p=0.003$)** | **−0.0704 [−0.0828, −0.0587] ($p=0.003$)** |

---

## Table 4. Adaptive Conformal Prediction Sets (`THR` vs. `APS` vs. `RAPS`, $\alpha = 0.10$) Across Training Frequency Strata on Official Test ($n = 5,486$)

| Model | Conformal Method | Marginal Cov (%) | Mean Set Size | `1–20` Rare (%) | `21–100` Low (%) | `101–500` Med (%) | `501+` Head (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF LinearSVC` | THR | 91.49 | 1.340 | 52.5 | 69.2 | 86.6 | 96.5 |
| `TF-IDF LinearSVC` | APS (det) / APS (rand) | 87.75 / 91.10 | **100.569 / 22.349** | 100.0 / 85.2 | 99.5 / 87.6 | 95.3 / 89.9 | 84.0 / 92.0 |
| `TF-IDF LinearSVC` | RAPS (det) / RAPS (rand) | 90.21 / 91.20 | 2.748 / 2.555 | 74.6 / 73.0 | 83.7 / 80.7 | 90.2 / 88.9 | 91.4 / 93.6 |
| `TF-IDF SGD LR` | THR / RAPS (rand) | 91.14 / 90.70 | 1.310 / 1.952 | 46.7 / 58.2 | 68.3 / 77.2 | 85.6 / 87.6 | 96.6 / 94.1 |
| `TF-IDF SGD LR` | APS (det) / APS (rand) | 87.86 / 91.07 | **108.778 / 12.865** | 99.2 / 80.3 | 99.5 / 87.9 | 98.6 / 89.5 | 83.3 / 92.2 |
| `RoBERTa-100M` | THR / RAPS (rand) | 90.47 / 91.09 | 1.391 / 2.207 | 44.3 / 64.8 | 65.7 / 77.4 | 85.2 / 88.5 | 96.1 / 94.1 |
| `RoBERTa-100M` | APS (det) / APS (rand) | 90.28 / 90.41 | **40.930** / 4.242 | 99.2 / 73.8 | 97.4 / 81.8 | 96.6 / 88.9 | 87.5 / 92.3 |
| **`Qwen3.5-4B`** | **THR (Tier 1)** | **90.76** | **1.377** | 50.8 | 69.2 | 84.3 | 96.2 |
| **`Qwen3.5-4B`** | APS (det) | 90.39 | **46.571** | 88.5 | 91.4 | 88.8 | 90.8 |
| **`Qwen3.5-4B`** | RAPS (det) | 90.61 | 1.839 | 54.1 | 72.7 | 82.3 | 96.0 |
| **`Qwen3.5-4B`** | **RAPS (rand, Tier 2)** | **90.78** | **1.794** | **56.6** | **74.4** | **84.9** | 95.3 |
| **`Qwen3.5-4B`** | **APS (rand, Tier 3)** | **90.63** | **3.480** | **65.6** | **79.7** | **87.5** | 93.5 |
| **`Qwen3.5-9B`** | **THR (Tier 1)** | **90.21** | **1.301** | 51.6 | 68.3 | 83.5 | 95.7 |
| **`Qwen3.5-9B`** | **RAPS (rand, Tier 2)** | **90.52** | **1.795** | **59.8** | **73.9** | **86.0** | 94.6 |
| **`Qwen3.5-9B`** | **APS (rand, Tier 3)** | **90.34** | **3.423** | **66.4** | **81.6** | **87.2** | 92.9 |

---

## Table 5. Exploratory Cross-Specialty Shift & Few-Shot Recalibration Probe (`TriCM-DF`, $n = 3,482$) and Post-Diagnostic Wording Sensitivity

| Frozen TCM-SD Model | TriCM Zero-Shot Acc (%) | TriCM Zero-Shot NLL | TriCM Zero-Shot Cov (%) | Recal. NLL | Recal. THR Cov (%) | Recal. THR Set Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF + LinearSVC` | 18.72 | 4.195 | 26.8 | 4.182 | 88.9 | 99.50 |
| `TF-IDF + SGD Logistic` | 18.64 | 4.122 | 16.1 | 4.017 | 89.6 | 85.30 |
| `RoBERTa-100M` (Zero-Trunc.) | 23.18 | 3.759 | 34.2 | 3.539 | 90.8 | 56.23 |
| `Qwen3.5-0.8B` | 22.92 | 3.877 | 32.9 | 3.496 | 90.0 | 48.08 |
| `Qwen3.5-2B` | 23.32 | 3.485 | **38.1** | 3.345 | 88.4 | 38.72 |
| **`Qwen3.5-4B`** | **25.47** | **3.455** | 37.8 | **3.257** | **89.6** | **37.19** |
| `Qwen3.5-9B` | 24.07 | 3.585 | 33.6 | 3.370 | 88.3 | 39.44 |

*Post-diagnostic wording sensitivity on Official Test (`Qwen3.5-4B`): Excluding all 849 records (15.48%) matching pre-specified post-diagnostic cues (`诊断为`, `确诊为`, etc.) yielded `clean_subset` ($n = 4,637$) Accuracy = **84.08%** (vs. 84.05% full), Calibrated NLL = **0.6508** (vs. 0.6597 full), and THR coverage = **90.81%** (vs. 90.76% full), ruling out leakage-driven performance inflation.*
