"""Generate 6 publication-grade 300-DPI figures directly from frozen Stage 3 & Stage 4 aggregate JSONs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AGG_DIR = ROOT / "reports/frozen_aggregates"
FIG_DIR = ROOT / "reports/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "linear": "#5B7C99",
    "encoder": "#D9822B",
    "llm": "#2E7D6B",
    "llm_best": "#1B4F43",
    "accent": "#C0392B",
    "muted": "#8C96A0",
}

MODEL_ORDER = [
    ("tfidf_linearsvc", "TF-IDF\nLinearSVC", "linear"),
    ("tfidf_sgd_logistic", "TF-IDF\nSGD LR", "linear"),
    ("roberta_100m_chunked", "RoBERTa\n100M*", "encoder"),
    ("qwen35_08b", "Qwen3.5\n0.8B", "llm"),
    ("qwen35_2b", "Qwen3.5\n2B", "llm"),
    ("qwen35_4b", "Qwen3.5\n4B", "llm_best"),
    ("qwen35_9b", "Qwen3.5\n9B", "llm"),
]


def load_jsons():
    test_data = json.loads((AGG_DIR / "official_test_results.json").read_text(encoding="utf-8"))
    tricm_data = json.loads((AGG_DIR / "stage3_tricm_shift_probe.json").read_text(encoding="utf-8"))
    return test_data, tricm_data


def make_fig1(test_data):
    models = test_data["models"]
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    colors = [COLORS[c] for _, _, c in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))

    acc = [models[k]["accuracy"] * 100 for k, _, _ in MODEL_ORDER]
    mf1 = [models[k]["macro_f1"] * 100 for k, _, _ in MODEL_ORDER]
    nll = [models[k]["calibrated_nll"] for k, _, _ in MODEL_ORDER]
    ece = [models[k]["calibrated_ece"] for k, _, _ in MODEL_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A: Accuracy & Macro-F1
    w = 0.38
    b1 = axes[0].bar(x - w / 2, acc, w, label="Accuracy (%)", color=colors, alpha=0.92, edgecolor="white")
    b2 = axes[0].bar(x + w / 2, mf1, w, label="Macro-F1 (%)", color=colors, alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.6)
    axes[0].set_ylim(40, 92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("A. Discrimination (Official Test, n=5,486)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    for i, v in enumerate(mf1):
        axes[0].text(x[i] + w / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Panel B: Calibrated NLL
    axes[1].bar(x, nll, 0.58, color=colors, alpha=0.9, edgecolor="white")
    axes[1].set_ylim(0.55, 0.86)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Calibrated NLL (lower is better)")
    axes[1].set_title("B. Probabilistic Proper Scoring (NLL)")
    for i, v in enumerate(nll):
        axes[1].text(x[i], v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel C: Calibrated ECE
    axes[2].bar(x, ece, 0.58, color=colors, alpha=0.9, edgecolor="white")
    axes[2].set_ylim(0, 0.056)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel("Calibrated ECE (lower is better)")
    axes[2].set_title("C. Calibration Error (ECE, 10 bins)")
    for i, v in enumerate(ece):
        axes[2].text(x[i], v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=7.3)

    fig.suptitle("Three-Generation Paradigm Comparison: Lexical Discrimination vs. Long-Tail Macro-F1 & Calibration", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_paradigm_and_calibration.png")
    plt.close(fig)


def make_fig2(test_data):
    models = test_data["models"]
    f3 = test_data["preregistered_families"]["F3_input_completeness"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel A: Homologous Scaling (0.8B -> 2B -> 4B -> 9B)
    scales = [0.8, 2.0, 4.0, 9.0]
    keys = ["qwen35_08b", "qwen35_2b", "qwen35_4b", "qwen35_9b"]
    acc = [models[k]["accuracy"] * 100 for k in keys]
    mf1 = [models[k]["macro_f1"] * 100 for k in keys]
    nll = [models[k]["calibrated_nll"] for k in keys]

    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax1.plot(scales, mf1, "o-", color=COLORS["llm_best"], linewidth=2.2, markersize=7, label="Macro-F1 (%)")
    l2 = ax1.plot(scales, acc, "s--", color=COLORS["linear"], linewidth=1.8, markersize=6, label="Accuracy (%)")
    l3 = ax2.plot(scales, nll, "^:", color=COLORS["accent"], linewidth=2.0, markersize=7, label="Calibrated NLL (right)")
    ax1.set_xscale("log")
    ax1.set_xticks(scales)
    ax1.set_xticklabels(["0.8B", "2B", "4B\n(Peak)", "9B"])
    ax1.set_xlabel("Homologous Qwen3.5 Parameter Scale (Log)")
    ax1.set_ylabel("Accuracy / Macro-F1 (%)")
    ax2.set_ylabel("Calibrated NLL (lower is better)", color=COLORS["accent"])
    ax1.set_ylim(48, 88)
    ax2.set_ylim(0.64, 0.71)
    ax1.set_title("A. Homologous Scaling Curve (Single 16GB GPU)")
    for s, v in zip(scales, mf1):
        ax1.annotate(f"{v:.2f}%", (s, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold", color=COLORS["llm_best"])
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8, loc="center right")

    # Panel B: F3 Input Completeness Ablation (Delta Accuracy & Delta Macro-F1 with 95% CI)
    ab_labels = ["Qwen3.5-4B\n(det+3072 vs 512)", "TF-IDF LinearSVC\n(+det vs cc+desc)", "TF-IDF SGD LR\n(+det vs cc+desc)"]
    ab_keys = ["4B_det3072_minus_4B_ccdesc512", "LinearSVC_det_minus_ccdesc", "SGD_LR_det_minus_ccdesc"]
    y_pos = np.arange(len(ab_keys))
    d_acc = [f3[k]["accuracy"]["point"] * 100 for k in ab_keys]
    e_acc = [[f3[k]["accuracy"]["point"] * 100 - f3[k]["accuracy"]["lower"] * 100 for k in ab_keys],
             [f3[k]["accuracy"]["upper"] * 100 - f3[k]["accuracy"]["point"] * 100 for k in ab_keys]]
    d_mf1 = [f3[k]["macro_f1"]["point"] * 100 for k in ab_keys]
    e_mf1 = [[f3[k]["macro_f1"]["point"] * 100 - f3[k]["macro_f1"]["lower"] * 100 for k in ab_keys],
             [f3[k]["macro_f1"]["upper"] * 100 - f3[k]["macro_f1"]["point"] * 100 for k in ab_keys]]

    h = 0.34
    axes[1].barh(y_pos - h / 2, d_acc, h, xerr=e_acc, capsize=3, color=COLORS["linear"], label="ΔAccuracy (%)", alpha=0.9)
    axes[1].barh(y_pos + h / 2, d_mf1, h, xerr=e_mf1, capsize=3, color=COLORS["llm"], label="ΔMacro-F1 (%)", alpha=0.9)
    axes[1].axvline(0, color="#333333", linestyle="--", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ab_labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Gain from Adding Clinical Detection Field (%, 95% CI)")
    axes[1].set_title("B. Clinical Input Completeness Gain (All p_Holm ≤ 0.011)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    for i, k in enumerate(ab_keys):
        axes[1].text(d_mf1[i] + e_mf1[1][i] + 0.15, y_pos[i] + h / 2, f"+{d_mf1[i]:.2f}% (p={f3[k]['macro_f1']['p_holm']:.3f})", va="center", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_homologous_scaling_and_input_ablation.png")
    plt.close(fig)


def make_fig3(test_data):
    models = test_data["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Set Size Explosion (log scale)
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    variants = [
        ("thr", "THR", "#2E7D6B"),
        ("raps_randomized", "RAPS (rand)", "#1F618D"),
        ("aps_randomized", "APS (rand)", "#D9822B"),
        ("aps_deterministic", "APS (det)", "#C0392B"),
    ]
    w = 0.2
    for idx, (vkey, vlbl, col) in enumerate(variants):
        vals = [models[k]["adaptive_conformal"][vkey]["metrics"]["mean_set_size"] for k, _, _ in MODEL_ORDER]
        axes[0].bar(x + (idx - 1.5) * w, vals, w, label=vlbl, color=col, alpha=0.9)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1.0, 180)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.8)
    axes[0].set_ylabel("Mean Prediction Set Size (Log Scale)")
    axes[0].set_title("A. Catastrophic APS Set Explosion vs. RAPS Recovery")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")

    # Panel B: Efficiency vs. Rare-Class Coverage Frontier for 4B and 9B
    for mkey, mlbl, marker, col in [("qwen35_4b", "Qwen3.5-4B", "o", COLORS["llm_best"]), ("qwen35_9b", "Qwen3.5-9B", "s", COLORS["encoder"])]:
        ac = models[mkey]["adaptive_conformal"]
        pts = [
            ("THR", ac["thr"]["metrics"]),
            ("RAPS-det", ac["raps_deterministic"]["metrics"]),
            ("RAPS-rand", ac["raps_randomized"]["metrics"]),
            ("APS-rand", ac["aps_randomized"]["metrics"]),
        ]
        xs = [m["mean_set_size"] for _, m in pts]
        ys = [m["by_train_frequency"]["1-20"]["coverage"] * 100 for _, m in pts]
        axes[1].plot(xs, ys, marker=marker, linestyle="-", linewidth=2, markersize=7, color=col, label=mlbl)
        for name, m in pts:
            if mkey == "qwen35_9b":
                axes[1].annotate(name, (m["mean_set_size"], m["by_train_frequency"]["1-20"]["coverage"] * 100),
                                 textcoords="offset points", xytext=(6, 5), fontsize=8, color=col)
    axes[1].axvspan(1.2, 1.5, color="#2E7D6B", alpha=0.08, label="Tier 1: Compact Efficiency")
    axes[1].axvspan(1.65, 2.0, color="#1F618D", alpha=0.08, label="Tier 2: Balanced RAPS")
    axes[1].axvspan(3.2, 3.7, color="#D9822B", alpha=0.08, label="Tier 3: High-Safety Net")
    axes[1].set_xlabel("Mean Conformal Set Size (Candidate Syndromes)")
    axes[1].set_ylabel("Rare-Stratum (1–20 Train Cases) Coverage (%)")
    axes[1].set_title("B. Three-Tier Clinical Triage Pareto Frontier (Official Test)")
    axes[1].legend(frameon=False, fontsize=7.8, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_conformal_pareto_and_explosion.png")
    plt.close(fig)


def make_fig4(test_data):
    models = test_data["models"]
    strata_order = ["1-20", "21-100", "101-500", "501+"]
    methods = [
        ("thr", "THR"),
        ("raps_deterministic", "RAPS (det)"),
        ("raps_randomized", "RAPS (rand)"),
        ("aps_randomized", "APS (rand)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
    x = np.arange(len(strata_order))
    w = 0.2
    cols = ["#5B7C99", "#2E7D6B", "#1B4F43", "#D9822B"]

    for ax, (mkey, title) in zip(axes, [("qwen35_4b", "A. Qwen3.5-4B (Official Test)"), ("qwen35_9b", "B. Qwen3.5-9B (Official Test)")]):
        ac = models[mkey]["adaptive_conformal"]
        for i, (vkey, vlbl) in enumerate(methods):
            vals = [ac[vkey]["metrics"]["by_train_frequency"][s]["coverage"] * 100 for s in strata_order]
            ax.bar(x + (i - 1.5) * w, vals, w, label=vlbl, color=cols[i], alpha=0.92)
        ax.axhline(90.0, color="#C0392B", linestyle="--", linewidth=1.2, label="Nominal Target (90%)")
        ax.set_xticks(x)
        ax.set_xticklabels(["1–20\n(Rare)", "21–100\n(Low)", "101–500\n(Medium)", "501+\n(Head)"])
        ax.set_ylim(35, 103)
        ax.set_title(title)
        ax.set_xlabel("Training Frequency Stratum")
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Stratum-Conditional Conformal Coverage on Official Test (α = 0.10)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stratum_coverage_heatmap.png")
    plt.close(fig)


def make_fig5(tricm_data):
    tm = tricm_data["models"]
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    colors = [COLORS[c] for _, _, c in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))

    zs_acc = [tm[k]["zero_shot_all"]["accuracy"] * 100 for k, _, _ in MODEL_ORDER]
    zs_cov = [tm[k]["zero_shot_heldout_50pct"]["empirical_coverage"] * 100 for k, _, _ in MODEL_ORDER]
    rc_cov = [tm[k]["recalibrated_thr_heldout_50pct"]["empirical_coverage"] * 100 for k, _, _ in MODEL_ORDER]
    rc_sz = [tm[k]["recalibrated_thr_heldout_50pct"]["mean_set_size"] for k, _, _ in MODEL_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    # Panel A: Zero-shot Accuracy & Recalibrated Set Size
    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax1.bar(x, zs_acc, 0.52, color=colors, alpha=0.88, label="Zero-Shot Acc (%)")
    ax2.plot(x, rc_sz, "o-", color=COLORS["accent"], linewidth=2.2, markersize=6.5, label="Recalibrated THR Set Size (right)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(10, 31)
    ax2.set_ylim(25, 112)
    ax1.set_ylabel("Zero-Shot Accuracy on TriCM-DF (%)")
    ax2.set_ylabel("Recalibrated THR Set Size (lower is better)", color=COLORS["accent"])
    ax1.set_title("A. Cross-Specialty Generalization (TriCM-DF, n=3,482)")
    for i, v in enumerate(zs_acc):
        ax1.text(x[i], v + 0.5, f"{v:.1f}%", ha="center", fontsize=7.5)
    for i, v in enumerate(rc_sz):
        ax2.annotate(f"{v:.1f}", (x[i], v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=COLORS["accent"], fontweight="bold")

    # Panel B: Coverage Collapse vs Few-Shot Domain Recalibration Recovery
    w = 0.36
    axes[1].bar(x - w / 2, zs_cov, w, color="#C0392B", alpha=0.75, label="Frozen TCM-SD Calibration (Zero-Shot)")
    axes[1].bar(x + w / 2, rc_cov, w, color="#2E7D6B", alpha=0.92, label="Domain-Recalibrated (50% Split)")
    axes[1].axhline(90.0, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 90% Target")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Held-out Empirical Coverage (%)")
    axes[1].set_title("B. Coverage Collapse & Few-Shot Recalibration Recovery")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_tricm_cross_specialty_shift.png")
    plt.close(fig)


def make_fig6(test_data):
    fams = test_data["preregistered_families"]
    rows = [
        ("F1: 4B − LinearSVC", fams["F1_paradigm_detection"]["4B_minus_LinearSVC"]),
        ("F1: 4B − SGD LR", fams["F1_paradigm_detection"]["4B_minus_SGD_LR"]),
        ("F1: 4B − RoBERTa-100M", fams["F1_paradigm_detection"]["4B_minus_RoBERTa100M"]),
        ("F2: 2B − 0.8B", fams["F2_homologous_scaling"]["2B_minus_08B"]),
        ("F2: 4B − 2B", fams["F2_homologous_scaling"]["4B_minus_2B"]),
        ("F2: 9B − 4B", fams["F2_homologous_scaling"]["9B_minus_4B"]),
        ("F3: 4B (det vs 512)", fams["F3_input_completeness"]["4B_det3072_minus_4B_ccdesc512"]),
        ("F3: SVC (+det vs base)", fams["F3_input_completeness"]["LinearSVC_det_minus_ccdesc"]),
        ("F3: LR (+det vs base)", fams["F3_input_completeness"]["SGD_LR_det_minus_ccdesc"]),
    ]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)

    # Panel A: Delta Macro-F1
    for i, (lbl, r) in enumerate(rows):
        m = r["macro_f1"]
        pt, lo, hi, ph = m["point"] * 100, m["lower"] * 100, m["upper"] * 100, m["p_holm"]
        col = COLORS["llm_best"] if ph < 0.05 else COLORS["muted"]
        axes[0].errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, capsize=3.5, markersize=6)
        axes[0].text(hi + 0.3, i, f"{pt:+.2f}% (p={ph:.3f})", va="center", fontsize=7.6, color=col, fontweight="bold" if ph < 0.05 else "normal")
    axes[0].axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-7.0, 15.5)
    axes[0].set_xlabel("ΔMacro-F1 (%, 95% Connected-Group Bootstrap CI)")
    axes[0].set_title("A. Co-Primary Endpoint 1: ΔMacro-F1")

    # Panel B: Delta Calibrated NLL (negative favors candidate)
    for i, (lbl, r) in enumerate(rows):
        m = r["nll"]
        pt, lo, hi, ph = m["point"], m["lower"], m["upper"], m["p_holm"]
        col = COLORS["accent"] if ph < 0.05 else COLORS["muted"]
        axes[1].errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="s", color=col, capsize=3.5, markersize=6)
        axes[1].text(hi + 0.006, i, f"{pt:+.4f} (p={ph:.3f})", va="center", fontsize=7.6, color=col, fontweight="bold" if ph < 0.05 else "normal")
    axes[1].axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    axes[1].set_xlim(-0.20, 0.11)
    axes[1].set_xlabel("ΔCalibrated NLL (< 0 favors candidate, 95% CI)")
    axes[1].set_title("B. Co-Primary Endpoint 2: ΔCalibrated NLL")

    fig.suptitle("Pre-Registered Paired Connected-Group Bootstrap Comparisons with Holm-Bonferroni Correction (Official Test, 5,147 Groups)", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_preregistered_bootstrap_forest.png")
    plt.close(fig)


def main():
    test_data, tricm_data = load_jsons()
    make_fig1(test_data)
    make_fig2(test_data)
    make_fig3(test_data)
    make_fig4(test_data)
    make_fig5(tricm_data)
    make_fig6(test_data)
    print("GENERATED 6 PUBLICATION FIGURES IN:", FIG_DIR)


if __name__ == "__main__":
    main()
